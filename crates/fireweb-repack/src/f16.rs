/// IEEE 754 binary16 (f16) to binary32 (f32) conversion.
/// Preserves exact bit semantics for normals, subnormals, signed zero, infinity, and NaN.
#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = (bits >> 10) & 0x1F;
    let mant = (bits & 0x03FF) as u32;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal f16 -> normalized f32
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let f32_exp = ((e + 127) as u32) << 23;
        return f32::from_bits(sign | f32_exp | (m << 13));
    } else if exp == 0x1F {
        // Inf or NaN
        let f32_exp = 0xFFu32 << 23;
        return f32::from_bits(sign | f32_exp | (mant << 13));
    }

    let f32_exp = ((exp as i32 - 15 + 127) as u32) << 23;
    f32::from_bits(sign | f32_exp | (mant << 13))
}

/// Convert f32 to IEEE 754 binary16 (round-to-nearest-even) for test data generation.
#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if mant == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7E00 | ((mant >> 13) as u16);
    }

    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00; // overflow to Inf
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign; // underflow to zero
        }
        let m = (mant | 0x0080_0000) >> (14 - new_exp);
        return sign | (m as u16);
    }

    let round_bit = 0x0000_1000u32;
    let mut m = mant + round_bit;
    let mut e = new_exp;
    if (m & 0x0080_0000) != 0 {
        m = 0;
        e += 1;
        if e >= 31 {
            return sign | 0x7C00;
        }
    }
    sign | ((e as u16) << 10) | ((m >> 13) as u16)
}
