#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF

// One work group per partial dot product, independent planes for R, G, B.
inline void reduce(double value, local double *scratch, global double *sums) {
    int i = get_local_id(0);
    scratch[i] = value;
    for (int offset = get_local_size(0)/2; offset; offset >>= 1) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (i < offset) scratch[i] += scratch[i + offset];
    }
    if (!i) sums[get_group_id(1)*get_num_groups(0) + get_group_id(0)] = scratch[0];
}

// Compute Dp + lambda * grad' W grad p, or the initial residual -lambda * grad' W grad f.
kernel void apply(global const double *p, global double *out,
                  global const float *d, global const float *wx, global const float *wy,
                  int w, int n, double lam, int init, global double *inv,
                  global double *direction, global double *sums, local double *scratch) {
    int i = get_global_id(0), c = get_global_id(1), j = i+c*n;
    double dot = 0;
    if (i < n) {
        int x = i%w, k = i-i/w;
        double l = x ? wx[k-1] : 0, r = x+1<w ? wx[k] : 0;
        double t = i>=w ? wy[i-w] : 0, b = i+w<n ? wy[i] : 0;
        double v = p[j], s = 0;
        if (l) s += l*(v-p[j-1]);
        if (r) s += r*(v-p[j+1]);
        if (t) s += t*(v-p[j-w]);
        if (b) s += b*(v-p[j+w]);
        if (init) {
            double m = 1.0/(d[i]+lam*l+lam*r+lam*t+lam*b);
            if (!c) inv[i] = m;
            out[j] = -lam*s;
            direction[j] = m*out[j];
            dot = direction[j]*out[j];
        } else {
            out[j] = d[i]*v + lam*s;
            dot = v*out[j];
        }
    }
    reduce(dot, scratch, sums);
}

kernel void step_x(global double *x, global double *r, global const double *inv,
                   global const double *p, global const double *ap, int n,
                   double a0, double a1, double a2, global double *sums, local double *scratch) {
    int i = get_global_id(0), c = get_global_id(1), j = i+c*n;
    double dot = 0;
    if (i < n) {
        double alpha = c==0 ? a0 : (c==1 ? a1 : a2);
        x[j] += alpha*p[j];
        r[j] -= alpha*ap[j];
        dot = r[j]*(inv[i]*r[j]);
    }
    reduce(dot, scratch, sums);
}

kernel void step_p(global double *p, global const double *r, global const double *inv,
                   int n, double b0, double b1, double b2) {
    int i = get_global_id(0), c = get_global_id(1), j = i+c*n;
    if (i < n) p[j] = inv[i]*r[j] + (c==0 ? b0 : (c==1 ? b1 : b2))*p[j];
}
