/* FP64 Jacobi-preconditioned CG for the same weighted grid as solver.py.
   The three channel solves share weights and synchronize on the stopping test.
   Only pixels with an incident edge can have a non-zero correction. */
#include <algorithm>
#include <array>
#include <cmath>
#include <future>
#include <vector>

namespace {
struct Pixel {
    int i;
    float left, right, top, bottom;
    double inv;
};

struct Plane {
    std::vector<double> x, r, p, ap;
    double rz = 0, initial = 0;

    explicit Plane(int n) : x(n), r(n), p(n), ap(n) {}
};

inline double smooth(const Pixel& a, const double* p, int w) {
    int i = a.i;
    double v = p[i], s = 0;
    if (a.left)   s += a.left   * (v - p[i-1]);
    if (a.right)  s += a.right  * (v - p[i+1]);
    if (a.top)    s += a.top    * (v - p[i-w]);
    if (a.bottom) s += a.bottom * (v - p[i+w]);
    return s;
}
}

extern "C" int denoiser_solve(const float* image, const float* d,
        const float* wx, const float* wy, float* out, int h, int w,
        double lam, int limit, double tol) noexcept {
    try {
        const int n = h*w;
        std::vector<Pixel> active;
        for (int i=0; i<n; ++i) {
            const int x = i%w, k = i-i/w;
            const float l = x ? wx[k-1] : 0, r = x+1<w ? wx[k] : 0;
            const float t = i>=w ? wy[i-w] : 0, b = i+w<n ? wy[i] : 0;
            if (l || r || t || b)
                active.push_back({i,l,r,t,b,1.0/(d[i]+lam*l+lam*r+lam*t+lam*b)});
        }
        std::array<Plane,3> channels{Plane(n), Plane(n), Plane(n)};
        for (int c=0; c<3; ++c) {
            auto& a = channels[c];
            for (const auto& e : active) a.ap[e.i] = image[3*e.i+c];
            for (const auto& e : active) {
                int i = e.i;
                a.r[i] = -lam*smooth(e,a.ap.data(),w);
                a.p[i] = e.inv*a.r[i];
                a.rz += a.p[i]*a.r[i];
            }
            a.initial = std::max(a.rz,1e-300);
        }

        int it = 0;
        while (it < limit) {
            const int count = std::min(20,limit-it);
            auto advance = [&](int c) {
                auto& a = channels[c];
                for (int j=0; j<count && a.rz>0; ++j) {
                    double pap = 0;
                    for (const auto& e : active) {
                        int i = e.i;
                        a.ap[i] = d[i]*a.p[i] + lam*smooth(e,a.p.data(),w);
                        pap += a.p[i]*a.ap[i];
                    }
                    double alpha = a.rz/std::max(pap,1e-300), next = 0;
                    for (const auto& e : active) {
                        int i = e.i;
                        a.x[i] += alpha*a.p[i];
                        a.r[i] -= alpha*a.ap[i];
                        next += a.r[i]*(e.inv*a.r[i]);
                    }
                    double beta = next/std::max(a.rz,1e-300);
                    for (const auto& e : active) {
                        int i = e.i;
                        a.p[i] = e.inv*a.r[i] + beta*a.p[i];
                    }
                    a.rz = next;
                }
            };
            auto red = std::async(std::launch::async, advance, 0);
            auto green = std::async(std::launch::async, advance, 1);
            advance(2);
            red.get();
            green.get();
            it += count;
            if (std::all_of(channels.begin(), channels.end(), [tol](const Plane& a){
                return std::sqrt(a.rz/a.initial) < tol;
            })) break;
        }
        for (int i=0; i<n; ++i)
            for (int c=0; c<3; ++c) out[3*i+c] = float(image[3*i+c]+channels[c].x[i]);
        return it;
    } catch (...) {
        return -1;
    }
}
