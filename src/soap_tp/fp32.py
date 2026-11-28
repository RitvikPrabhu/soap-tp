"""FP32 coefficients, bias correction and residual checks."""
import torch


def scalar(value, reference, *, beta=False, positive=False):
    result = torch.as_tensor(value, dtype=reference.dtype, device=reference.device)
    if result.ndim or not bool(torch.isfinite(result)) or not bool(result >= 0):
        raise ValueError('Require a finite nonnegative scalar after dtype conversion')
    if (beta and not bool(result < 1)) or (positive and not bool(result > 0)):
        raise ValueError('Scalar outside supported domain after dtype conversion')
    return result


def integer_power(base, exponent):
    """Multiply-only squaring; exponent is never converted to a real dtype."""
    if not isinstance(exponent, int) or exponent < 0:
        raise ValueError('Require a nonnegative integer exponent')
    result = torch.ones_like(base)
    while exponent:
        if exponent & 1:
            result = result*base
        exponent >>= 1
        if exponent:
            base = base*base
    return result


def coefficients(state, reference, lr, betas, eps, decay):
    configuration = (lr, *betas, eps, decay)
    if state.get('_scalar_configuration') != configuration:
        rate, beta1, beta2, epsilon, weight_decay = (
            scalar(v, reference, beta=i in (1, 2))
            for i, v in enumerate(configuration))
        one = torch.ones_like(rate)
        decay_coefficient = -(rate*weight_decay)
        if not bool(torch.isfinite(decay_coefficient)):
            raise ValueError('Nonfinite decay coefficient in selected dtype')
        state['_scalar_configuration'] = configuration
        state['_scalars'] = dict(lr=rate, beta1=beta1, beta2=beta2,
            complement1=one-beta1, complement2=one-beta2, eps=epsilon,
            decay=decay_coefficient)
    return state['_scalars']


def step_size(c, step, correct_bias):
    if not correct_bias:
        return c['lr']
    # Compute the bias-correction ratio before multiplying by the learning rate.
    return c['lr']*((1-integer_power(c['beta2'], step)).sqrt()
                    /(1-integer_power(c['beta1'], step)))


def ema_(target, operand, beta, complement):
    # Keep the preceding multiply and the weighted addition separate.
    return target.mul_(beta).addcmul_(operand, complement, value=1)


def bits(value):
    if value.dtype != torch.float32 or value.numel() != 1:
        raise ValueError('Require a single FP32 guard operand')
    return int(value.detach().view(torch.int32).item()) & 0xffffffff


def nonnegative_ratio(bits):
    sign, exponent, fraction = bits >> 31, (bits >> 23) & 255, bits & ((1 << 23)-1)
    if exponent == 255 or (sign and (exponent or fraction)):
        return None
    significand = fraction if exponent == 0 else (1 << 23)+fraction
    power = -149 if exponent == 0 else exponent-150
    return (significand << power, 1) if power >= 0 else (significand, 1 << -power)


def relative_residual(bits):
    value = nonnegative_ratio(bits)
    return value is not None and value[0]*5000 <= value[1]


def orthogonality(bits, dimension):
    value = nonnegative_ratio(bits)
    if value is None or dimension < 1:
        return False
    numerator, denominator = value
    difference = numerator*500000-denominator
    return difference <= 0 or difference*difference <= dimension*(100*denominator)**2


def qr_residual(residual_bits, power_norm_bits):
    residual, power = nonnegative_ratio(residual_bits), nonnegative_ratio(power_norm_bits)
    if residual is None or power is None:
        return False
    xn, xd = residual
    yn, yd = power
    return xn*500000*yd <= xd*(yd+100*yn)
