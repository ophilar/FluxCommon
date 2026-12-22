// Staged, unpublished FluxCommon numerical-kernel experiment.
// Validated finite inputs, contiguous row-major layout. No fast math,
// architecture-specific instructions, platform dependencies or allocation.
// A future production binding must validate buffer bounds and dimensions.
#[no_mangle]
pub unsafe extern "C" fn marginal_batch(
    points: *const f64, rows: usize, dimensions: usize,
    boxes: *const f64, count: usize, out: *mut f64
) {
    let points = std::slice::from_raw_parts(points, rows * dimensions);
    let boxes = std::slice::from_raw_parts(boxes, count * dimensions * 2);
    let out = std::slice::from_raw_parts_mut(out, rows);
    for r in 0..rows {
        let mut sum = 0.0;
        for b in 0..count {
            let mut volume = 1.0;
            for i in 0..dimensions {
                let a = points[r * dimensions + i];
                let lower = boxes[b * dimensions * 2 + i];
                let upper = boxes[b * dimensions * 2 + dimensions + i];
                let clipped = if a < upper { a } else { upper };
                let width = clipped - lower;
                volume *= if width > 0.0 { width } else { 0.0 };
            }
            sum += volume;
        }
        out[r] = sum;
    }
}

#[no_mangle]
pub unsafe extern "C" fn gaussian_draw_batch(
    means: *const f64, sds: *const f64, lower: *const f64,
    normals: *const f64, rows: usize, dimensions: usize, out: *mut f64
) {
    let means = std::slice::from_raw_parts(means, dimensions);
    let sds = std::slice::from_raw_parts(sds, dimensions);
    let lower = std::slice::from_raw_parts(lower, dimensions * dimensions);
    let normals = std::slice::from_raw_parts(normals, rows * dimensions);
    let out = std::slice::from_raw_parts_mut(out, rows * dimensions);
    for r in 0..rows {
        for i in 0..dimensions {
            let mut dot = 0.0;
            for j in 0..dimensions {
                dot += lower[i * dimensions + j] * normals[r * dimensions + j];
            }
            out[r * dimensions + i] = means[i] + sds[i] * dot;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn marginal_and_rank_deficient_draws() {
        let points = [0.5, 0.5, 1.0, 1.0, 0.0, 1.0];
        let box_data = [0.0, 0.0, 1.0, 1.0];
        let mut out = [0.0; 3];
        unsafe { marginal_batch(points.as_ptr(),3,2,box_data.as_ptr(),1,out.as_mut_ptr()); }
        assert_eq!(out,[0.25,1.0,0.0]);
        let means=[0.25,0.5];let sds=[0.5,0.0];let lower=[1.0,0.0,1.0,0.0];let latent=[0.5,1.0,-0.5,0.0];
        let mut draws=[0.0;4];
        unsafe { gaussian_draw_batch(means.as_ptr(),sds.as_ptr(),lower.as_ptr(),latent.as_ptr(),2,2,draws.as_mut_ptr()); }
        assert_eq!(draws,[0.5,0.5,0.0,0.5]);
    }
}
