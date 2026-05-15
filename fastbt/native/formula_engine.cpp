/*
 */

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <string>
#include <sstream>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <regex>
#include <cmath>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <omp.h>

namespace py = pybind11;
using idx_t = std::ptrdiff_t;

static int g_num_threads = 4;
static int g_batch_parallel = 1;
constexpr double NAN_VAL = std::numeric_limits<double>::quiet_NaN();

static std::unordered_map<std::string, bool> g_operator_optimized = {
    {"ts_sum", true},
    {"ts_mean", true},
};

inline bool get_operator_mode(const std::string& op) {
    auto it = g_operator_optimized.find(op);
    if (it == g_operator_optimized.end()) return false;
    return it->second;
}

inline void set_operator_mode(const std::string& op, bool enabled) {
    auto it = g_operator_optimized.find(op);
    if (it == g_operator_optimized.end()) {
        throw std::runtime_error("Unknown operator kernel mode: " + op);
    }
    it->second = enabled;
}

inline bool is_valid(double x) { return std::isfinite(x); }
inline bool is_rankable(double x) { return !std::isnan(x); }

bool parse_full_double(const std::string& text, double& out) {
    try {
        size_t pos = 0;
        out = std::stod(text, &pos);
        while (pos < text.size() && text[pos] == ' ') ++pos;
        return pos == text.size();
    } catch (...) {
        return false;
    }
}

// ============================================================
// ============================================================

void ts_mean_inplace(double* data, double* out, idx_t ns, idx_t nt, int w) {
    #pragma omp parallel for schedule(dynamic) num_threads(g_num_threads)
    for (idx_t s = 0; s < ns; ++s) {
        double* in = data + s * nt; double* o = out + s * nt;
        for (idx_t t = 0; t < nt; ++t) {
            if (t < w - 1) { o[t] = NAN_VAL; continue; }
            double sum = 0; bool ok = true;
            for (int k = 0; k < w && ok; ++k) { double v = in[t-w+1+k]; ok = is_valid(v); sum += v; }
            o[t] = ok ? sum/w : NAN_VAL;
        }
    }
}

void ts_sum_inplace(double* data, double* out, idx_t ns, idx_t nt, int w) {
    #pragma omp parallel for schedule(dynamic) num_threads(g_num_threads)
    for (idx_t s = 0; s < ns; ++s) {
        double* in = data + s * nt; double* o = out + s * nt;
        for (idx_t t = 0; t < nt; ++t) {
            if (t < w - 1) { o[t] = NAN_VAL; continue; }
            double sum = 0; bool ok = true;
            for (int k = 0; k < w && ok; ++k) { double v = in[t-w+1+k]; ok = is_valid(v); sum += v; }
            o[t] = ok ? sum : NAN_VAL;
        }
    }
}

void ts_std_inplace(double* data, double* out, idx_t ns, idx_t nt, int w) {
    #pragma omp parallel for schedule(dynamic) num_threads(g_num_threads)
    for (idx_t s = 0; s < ns; ++s) {
        double* in = data + s * nt; double* o = out + s * nt;
        for (idx_t t = 0; t < nt; ++t) {
            if (t < w - 1) { o[t] = NAN_VAL; continue; }
            double sum = 0; bool ok = true;
            for (int k = 0; k < w && ok; ++k) { double v = in[t-w+1+k]; ok = is_valid(v); sum += v; }
            if (!ok) { o[t] = NAN_VAL; continue; }
            double mean = sum / w, sq = 0;
            for (int k = 0; k < w; ++k) { double d = in[t-w+1+k] - mean; sq += d*d; }
            o[t] = std::sqrt(sq / (w - 1));
        }
    }
}

void ts_rank_inplace(double* data, double* out, idx_t ns, idx_t nt, int w) {
    #pragma omp parallel for schedule(dynamic) num_threads(g_num_threads)
    for (idx_t s = 0; s < ns; ++s) {
        std::vector<double> wv(w);
        double* in = data + s * nt; double* o = out + s * nt;
        for (idx_t t = 0; t < nt; ++t) {
            if (t < w - 1) { o[t] = NAN_VAL; continue; }
            int cnt = 0;
            for (int k = 0; k < w; ++k) { double v = in[t-w+1+k]; if (is_valid(v)) wv[cnt++] = v; }
            if (cnt < w) { o[t] = NAN_VAL; continue; }
            double cur = in[t]; int less = 0, eq = 0;
            for (int k = 0; k < cnt; ++k) { if (wv[k] < cur) less++; else if (wv[k] == cur) eq++; }
            o[t] = (less + (eq + 1.0) / 2.0) / cnt;
        }
    }
}

void ts_delay_inplace(double* data, double* out, idx_t ns, idx_t nt, int n) {
    #pragma omp parallel for num_threads(g_num_threads)
    for (idx_t s = 0; s < ns; ++s) {
        double* in = data + s * nt; double* o = out + s * nt;
        for (idx_t t = 0; t < nt; ++t) o[t] = (t >= n) ? in[t-n] : NAN_VAL;
    }
}

void ts_delta_inplace(double* data, double* out, idx_t ns, idx_t nt, int n) {
    #pragma omp parallel for num_threads(g_num_threads)
    for (idx_t s = 0; s < ns; ++s) {
        double* in = data + s * nt; double* o = out + s * nt;
        for (idx_t t = 0; t < nt; ++t) {
            if (t < n) { o[t] = NAN_VAL; continue; }
            double c = in[t], p = in[t-n];
            o[t] = (is_valid(c) && is_valid(p)) ? c - p : NAN_VAL;
        }
    }
}

void ts_slope_inplace(double* data, double* out, idx_t ns, idx_t nt, int w) {
    #pragma omp parallel for schedule(dynamic) num_threads(g_num_threads)
    for (idx_t s = 0; s < ns; ++s) {
        double* in = data + s * nt; double* o = out + s * nt;
        for (idx_t t = 0; t < nt; ++t) {
            if (t < w - 1) { o[t] = NAN_VAL; continue; }
            double sx = 0, sy = 0, sxy = 0, sx2 = 0; bool ok = true;
            for (int k = 0; k < w && ok; ++k) {
                double y = in[t-w+1+k], x = (double)k;
                ok = is_valid(y); sx += x; sy += y; sxy += x*y; sx2 += x*x;
            }
            if (!ok) { o[t] = NAN_VAL; continue; }
            double n = w, denom = n * sx2 - sx * sx;
            o[t] = (std::abs(denom) < 1e-15) ? NAN_VAL : (n * sxy - sx * sy) / denom;
        }
    }
}

void ts_intercept_inplace(double* data, double* out, idx_t ns, idx_t nt, int w) {
    #pragma omp parallel for schedule(dynamic) num_threads(g_num_threads)
    for (idx_t s = 0; s < ns; ++s) {
        double* in = data + s * nt; double* o = out + s * nt;
        for (idx_t t = 0; t < nt; ++t) {
            if (t < w - 1) { o[t] = NAN_VAL; continue; }
            double sx = 0, sy = 0, sxy = 0, sx2 = 0; bool ok = true;
            for (int k = 0; k < w && ok; ++k) {
                double y = in[t-w+1+k], x = (double)k;
                ok = is_valid(y); sx += x; sy += y; sxy += x*y; sx2 += x*x;
            }
            if (!ok) { o[t] = NAN_VAL; continue; }
            double n = w, denom = n * sx2 - sx * sx;
            if (std::abs(denom) < 1e-15) { o[t] = NAN_VAL; continue; }
            double slope = (n * sxy - sx * sy) / denom;
            o[t] = (sy - slope * sx) / n;
        }
    }
}

void ts_decay_linear_inplace(double* data, double* out, idx_t ns, idx_t nt, int w) {
    double wsum = w * (w + 1) / 2.0;
    #pragma omp parallel for schedule(dynamic) num_threads(g_num_threads)
    for (idx_t s = 0; s < ns; ++s) {
        double* in = data + s * nt; double* o = out + s * nt;
        for (idx_t t = 0; t < nt; ++t) {
            if (t < w - 1) { o[t] = NAN_VAL; continue; }
            double sum = 0; bool ok = true;
            for (int k = 0; k < w && ok; ++k) {
                double v = in[t-w+1+k]; ok = is_valid(v); sum += v * (k + 1);
            }
            o[t] = ok ? sum / wsum : NAN_VAL;
        }
    }
}

void ts_arg_max_inplace(double* data, double* out, idx_t ns, idx_t nt, int w) {
    #pragma omp parallel for schedule(dynamic) num_threads(g_num_threads)
    for (idx_t s = 0; s < ns; ++s) {
        double* in = data + s * nt; double* o = out + s * nt;
        for (idx_t t = 0; t < nt; ++t) {
            if (t < w - 1) { o[t] = NAN_VAL; continue; }
            double maxv = -1e300; int pos = -1; bool ok = true;
            for (int k = 0; k < w && ok; ++k) {
                double v = in[t-w+1+k]; ok = is_valid(v);
                if (v > maxv) { maxv = v; pos = k; }
            }
            o[t] = ok ? (double)(w - 1 - pos) : NAN_VAL;
        }
    }
}

void ts_arg_min_inplace(double* data, double* out, idx_t ns, idx_t nt, int w) {
    #pragma omp parallel for schedule(dynamic) num_threads(g_num_threads)
    for (idx_t s = 0; s < ns; ++s) {
        double* in = data + s * nt; double* o = out + s * nt;
        for (idx_t t = 0; t < nt; ++t) {
            if (t < w - 1) { o[t] = NAN_VAL; continue; }
            double minv = 1e300; int pos = -1; bool ok = true;
            for (int k = 0; k < w && ok; ++k) {
                double v = in[t-w+1+k]; ok = is_valid(v);
                if (v < minv) { minv = v; pos = k; }
            }
            o[t] = ok ? (double)(w - 1 - pos) : NAN_VAL;
        }
    }
}

void ts_max_inplace(double* data, double* out, idx_t ns, idx_t nt, int w) {
    #pragma omp parallel for schedule(dynamic) num_threads(g_num_threads)
    for (idx_t s = 0; s < ns; ++s) {
        double* in = data + s * nt; double* o = out + s * nt;
        for (idx_t t = 0; t < nt; ++t) {
            if (t < w - 1) { o[t] = NAN_VAL; continue; }
            double maxv = -1e300; bool ok = true;
            for (int k = 0; k < w && ok; ++k) {
                double v = in[t-w+1+k]; ok = is_valid(v);
                if (v > maxv) maxv = v;
            }
            o[t] = ok ? maxv : NAN_VAL;
        }
    }
}

void ts_min_inplace(double* data, double* out, idx_t ns, idx_t nt, int w) {
    #pragma omp parallel for schedule(dynamic) num_threads(g_num_threads)
    for (idx_t s = 0; s < ns; ++s) {
        double* in = data + s * nt; double* o = out + s * nt;
        for (idx_t t = 0; t < nt; ++t) {
            if (t < w - 1) { o[t] = NAN_VAL; continue; }
            double minv = 1e300; bool ok = true;
            for (int k = 0; k < w && ok; ++k) {
                double v = in[t-w+1+k]; ok = is_valid(v);
                if (v < minv) minv = v;
            }
            o[t] = ok ? minv : NAN_VAL;
        }
    }
}

void ts_zscore_inplace(double* data, double* out, idx_t ns, idx_t nt, int w) {
    #pragma omp parallel for schedule(dynamic) num_threads(g_num_threads)
    for (idx_t s = 0; s < ns; ++s) {
        double* in = data + s * nt; double* o = out + s * nt;
        for (idx_t t = 0; t < nt; ++t) {
            if (t < w - 1) { o[t] = NAN_VAL; continue; }
            double sum = 0; bool ok = true;
            for (int k = 0; k < w && ok; ++k) { double v = in[t-w+1+k]; ok = is_valid(v); sum += v; }
            if (!ok) { o[t] = NAN_VAL; continue; }
            double mean = sum / w, sq = 0;
            for (int k = 0; k < w; ++k) { double d = in[t-w+1+k] - mean; sq += d*d; }
            double std = std::sqrt(sq / (w - 1));
            o[t] = (std > 1e-10) ? (in[t] - mean) / std : 0.0;
        }
    }
}

// ============================================================
// ============================================================

void ts_sum_inplace_opt(double* data, double* out, idx_t ns, idx_t nt, int w) {
    if (w <= 1) {
        ts_sum_inplace(data, out, ns, nt, w);
        return;
    }
    #pragma omp parallel for schedule(dynamic) num_threads(g_num_threads)
    for (idx_t s = 0; s < ns; ++s) {
        double* in = data + s * nt;
        double* o = out + s * nt;
        double sum = 0.0;
        int invalid_cnt = 0;
        for (idx_t t = 0; t < nt; ++t) {
            double add_v = in[t];
            if (is_valid(add_v)) sum += add_v;
            else invalid_cnt++;

            if (t >= w) {
                double rm_v = in[t - w];
                if (is_valid(rm_v)) sum -= rm_v;
                else invalid_cnt--;
            }

            if (t < w - 1) {
                o[t] = NAN_VAL;
            } else {
                o[t] = (invalid_cnt == 0) ? sum : NAN_VAL;
            }
        }
    }
}

void ts_mean_inplace_opt(double* data, double* out, idx_t ns, idx_t nt, int w) {
    if (w <= 1) {
        ts_mean_inplace(data, out, ns, nt, w);
        return;
    }
    #pragma omp parallel for schedule(dynamic) num_threads(g_num_threads)
    for (idx_t s = 0; s < ns; ++s) {
        double* in = data + s * nt;
        double* o = out + s * nt;
        double sum = 0.0;
        int invalid_cnt = 0;
        for (idx_t t = 0; t < nt; ++t) {
            double add_v = in[t];
            if (is_valid(add_v)) sum += add_v;
            else invalid_cnt++;

            if (t >= w) {
                double rm_v = in[t - w];
                if (is_valid(rm_v)) sum -= rm_v;
                else invalid_cnt--;
            }

            if (t < w - 1) {
                o[t] = NAN_VAL;
            } else {
                o[t] = (invalid_cnt == 0) ? (sum / w) : NAN_VAL;
            }
        }
    }
}

inline void ts_sum_dispatch(double* data, double* out, idx_t ns, idx_t nt, int w) {
    if (get_operator_mode("ts_sum")) ts_sum_inplace_opt(data, out, ns, nt, w);
    else ts_sum_inplace(data, out, ns, nt, w);
}

inline void ts_mean_dispatch(double* data, double* out, idx_t ns, idx_t nt, int w) {
    if (get_operator_mode("ts_mean")) ts_mean_inplace_opt(data, out, ns, nt, w);
    else ts_mean_inplace(data, out, ns, nt, w);
}

// ============================================================
// ============================================================

void cs_rank_inplace(double* data, double* out, idx_t ns, idx_t nt) {
    #pragma omp parallel for schedule(dynamic) num_threads(g_num_threads)
    for (idx_t t = 0; t < nt; ++t) {
        std::vector<std::pair<double,idx_t>> vals; vals.reserve(ns);
        for (idx_t s = 0; s < ns; ++s) {
            double v = data[s*nt+t];
            if (is_rankable(v)) vals.push_back({v, s}); else out[s*nt+t] = NAN_VAL;
        }
        if (vals.empty()) continue;
        std::sort(vals.begin(), vals.end());
        idx_t n = vals.size(), i = 0;
        while (i < n) {
            idx_t j = i; while (j < n && vals[j].first == vals[i].first) ++j;
            double pct = (i + 1 + j) / 2.0 / n;
            for (idx_t k = i; k < j; ++k) out[vals[k].second * nt + t] = pct;
            i = j;
        }
    }
}

void cs_zscore_inplace(double* data, double* out, idx_t ns, idx_t nt) {
    #pragma omp parallel for schedule(dynamic) num_threads(g_num_threads)
    for (idx_t t = 0; t < nt; ++t) {
        double sum = 0; int cnt = 0;
        for (idx_t s = 0; s < ns; ++s) { double v = data[s*nt+t]; if (is_valid(v)) { sum += v; cnt++; } }
        if (cnt == 0) { for (idx_t s = 0; s < ns; ++s) out[s*nt+t] = NAN_VAL; continue; }
        if (cnt == 1) {
            for (idx_t s = 0; s < ns; ++s) {
                double v = data[s*nt+t];
                out[s*nt+t] = is_valid(v) ? 0.0 : NAN_VAL;
            }
            continue;
        }
        double mean = sum / cnt, sq = 0;
        for (idx_t s = 0; s < ns; ++s) { double v = data[s*nt+t]; if (is_valid(v)) sq += (v-mean)*(v-mean); }
        double std = std::sqrt(sq / cnt); if (std < 1e-10) std = 0.001;
        for (idx_t s = 0; s < ns; ++s) { double v = data[s*nt+t]; out[s*nt+t] = is_valid(v) ? (v-mean)/std : NAN_VAL; }
    }
}

void cs_minmax_inplace(double* data, double* out, idx_t ns, idx_t nt) {
    #pragma omp parallel for schedule(dynamic) num_threads(g_num_threads)
    for (idx_t t = 0; t < nt; ++t) {
        double minv = 1e300, maxv = -1e300;
        for (idx_t s = 0; s < ns; ++s) {
            double v = data[s*nt+t]; if (is_valid(v)) { minv = std::min(minv, v); maxv = std::max(maxv, v); }
        }
        double range = maxv - minv; if (range < 1e-15) range = 1.0;
        for (idx_t s = 0; s < ns; ++s) {
            double v = data[s*nt+t]; out[s*nt+t] = is_valid(v) ? (v - minv) / range : NAN_VAL;
        }
    }
}

void normalize_inplace(double* data, double* out, idx_t ns, idx_t nt, bool use_std) {
    #pragma omp parallel for schedule(dynamic) num_threads(g_num_threads)
    for (idx_t t = 0; t < nt; ++t) {
        double sum = 0; int cnt = 0;
        for (idx_t s = 0; s < ns; ++s) { double v = data[s*nt+t]; if (is_valid(v)) { sum += v; cnt++; } }
        if (cnt == 0) { for (idx_t s = 0; s < ns; ++s) out[s*nt+t] = NAN_VAL; continue; }
        double mean = sum / cnt;
        if (use_std) {
            double sq = 0;
            for (idx_t s = 0; s < ns; ++s) { double v = data[s*nt+t]; if (is_valid(v)) sq += (v-mean)*(v-mean); }
            double std = std::sqrt(sq / cnt);
            // Match Python factorgen.py logic: std[std == 0] = 0.001
            // Use small epsilon for float equality check
            if (std < 1e-15) std = 0.001;
            for (idx_t s = 0; s < ns; ++s) { double v = data[s*nt+t]; out[s*nt+t] = is_valid(v) ? (v-mean)/std : NAN_VAL; }
        } else {
            for (idx_t s = 0; s < ns; ++s) { double v = data[s*nt+t]; out[s*nt+t] = is_valid(v) ? v-mean : NAN_VAL; }
        }
    }
}

// ts_corr: rolling correlation between two series
void ts_corr_inplace(double* x, double* y, double* out, idx_t ns, idx_t nt, int w) {
    #pragma omp parallel for schedule(dynamic) num_threads(g_num_threads)
    for (idx_t s = 0; s < ns; ++s) {
        double* inx = x + s * nt; double* iny = y + s * nt; double* o = out + s * nt;
        for (idx_t t = 0; t < nt; ++t) {
            if (t < w - 1) { o[t] = NAN_VAL; continue; }
            double sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0; int cnt = 0;
            for (int k = 0; k < w; ++k) {
                double vx = inx[t-w+1+k], vy = iny[t-w+1+k];
                if (!is_valid(vx) || !is_valid(vy)) continue;
                sx += vx; sy += vy; sxx += vx*vx; syy += vy*vy; sxy += vx*vy; cnt++;
            }
            if (cnt < 2) { o[t] = NAN_VAL; continue; }
            double mx = sx/cnt, my = sy/cnt;
            double var_x = sxx/cnt - mx*mx, var_y = syy/cnt - my*my;
            double cov = sxy/cnt - mx*my;
            double denom = std::sqrt(var_x) * std::sqrt(var_y);
            o[t] = (denom > 1e-10) ? cov / denom : NAN_VAL;
        }
    }
}

// ts_trend_r2: R-squared of linear regression
void ts_trend_r2_inplace(double* data, double* out, idx_t ns, idx_t nt, int w) {
    #pragma omp parallel for schedule(dynamic) num_threads(g_num_threads)
    for (idx_t s = 0; s < ns; ++s) {
        double* in = data + s * nt; double* o = out + s * nt;
        for (idx_t t = 0; t < nt; ++t) {
            if (t < w - 1) { o[t] = NAN_VAL; continue; }
            double sx = 0, sy = 0, sxy = 0, sx2 = 0, sy2 = 0; bool ok = true;
            for (int k = 0; k < w && ok; ++k) {
                double y = in[t-w+1+k], x = (double)k;
                ok = is_valid(y); sx += x; sy += y; sxy += x*y; sx2 += x*x; sy2 += y*y;
            }
            if (!ok) { o[t] = NAN_VAL; continue; }
            double n = w, denom = n * sx2 - sx * sx;
            if (std::abs(denom) < 1e-15) { o[t] = NAN_VAL; continue; }
            double slope = (n * sxy - sx * sy) / denom;
            double intercept = (sy - slope * sx) / n;
            // Calculate SST and SSR
            double sst = 0, ssr = 0, mean_y = sy / n;
            for (int k = 0; k < w; ++k) {
                double y = in[t-w+1+k], x = (double)k;
                double y_pred = slope * x + intercept;
                sst += (y - mean_y) * (y - mean_y);
                ssr += (y - y_pred) * (y - y_pred);
            }
            o[t] = (sst > 1e-15) ? 1.0 - ssr / sst : 0.0;
        }
    }
}

// cs_winsorize: cross-sectional winsorization using linear interpolation quantile
void cs_winsorize_inplace(double* data, double* out, idx_t ns, idx_t nt, double p) {
    #pragma omp parallel for schedule(dynamic) num_threads(g_num_threads)
    for (idx_t t = 0; t < nt; ++t) {
        std::vector<double> vals; vals.reserve(ns);
        for (idx_t s = 0; s < ns; ++s) {
            double v = data[s*nt+t];
            if (is_valid(v)) vals.push_back(v);
        }
        if (vals.empty()) {
            for (idx_t s = 0; s < ns; ++s) out[s*nt+t] = NAN_VAL;
            continue;
        }
        std::sort(vals.begin(), vals.end());
        int n = (int)vals.size();
        
        // Linear interpolation quantile (matches numpy's nanquantile default)
        auto quantile = [&vals, n](double q) -> double {
            double idx = q * (n - 1);
            int lo = (int)std::floor(idx);
            int hi = (int)std::ceil(idx);
            if (lo == hi) return vals[lo];
            double frac = idx - lo;
            return vals[lo] * (1 - frac) + vals[hi] * frac;
        };
        
        double lo = quantile(p);
        double hi = quantile(1.0 - p);
        
        for (idx_t s = 0; s < ns; ++s) {
            double v = data[s*nt+t];
            out[s*nt+t] = is_valid(v) ? std::max(lo, std::min(hi, v)) : NAN_VAL;
        }
    }
}

// signed_power: sign(x) * abs(x)^y
void signed_power_inplace(double* x, double scalar, double* out, idx_t n) {
    #pragma omp parallel for num_threads(g_num_threads)
    for (idx_t i = 0; i < n; ++i) {
        if (!is_valid(x[i])) out[i] = NAN_VAL;
        else {
            double sign = (x[i] > 0) ? 1.0 : (x[i] < 0 ? -1.0 : 0.0);
            out[i] = sign * std::pow(std::abs(x[i]), scalar);
        }
    }
}

// clip: clip values between lo and hi
void clip_inplace(double* x, double lo, double hi, double* out, idx_t n) {
    #pragma omp parallel for num_threads(g_num_threads)
    for (idx_t i = 0; i < n; ++i) {
        out[i] = is_valid(x[i]) ? std::max(lo, std::min(hi, x[i])) : NAN_VAL;
    }
}

// where: conditional selection
void where_inplace(double* cond, double* x, double* y, double* out, idx_t n) {
    #pragma omp parallel for num_threads(g_num_threads)
    for (idx_t i = 0; i < n; ++i) {
        // cond is treated as boolean: non-zero and non-NaN is true
        if (!is_valid(cond[i])) out[i] = y[i];  // NaN condition uses y
        else out[i] = (cond[i] != 0) ? x[i] : y[i];
    }
}

void trend_inplace(double* buy, double* sell, double* out, idx_t ns, idx_t nt) {
    #pragma omp parallel for num_threads(g_num_threads)
    for (idx_t s = 0; s < ns; ++s) {
        double state = 0.0;
        double* b = buy + s * nt;
        double* sl = sell + s * nt;
        double* o = out + s * nt;
        for (idx_t t = 0; t < nt; ++t) {
            bool buy_hit = is_valid(b[t]) && b[t] != 0.0;
            bool sell_hit = is_valid(sl[t]) && sl[t] != 0.0;
            if (buy_hit) state = 1.0;
            else if (sell_hit) state = 0.0;
            o[t] = state;
        }
    }
}

void cross_above_inplace(double* x, double* y, double* out, idx_t ns, idx_t nt) {
    #pragma omp parallel for num_threads(g_num_threads)
    for (idx_t s = 0; s < ns; ++s) {
        double* xs = x + s * nt;
        double* ys = y + s * nt;
        double* o = out + s * nt;
        o[0] = NAN_VAL;
        for (idx_t t = 1; t < nt; ++t) {
            double xc = xs[t], yc = ys[t], xp = xs[t - 1], yp = ys[t - 1];
            if (!is_valid(xc) || !is_valid(yc) || !is_valid(xp) || !is_valid(yp)) {
                o[t] = NAN_VAL;
            } else {
                o[t] = (xc > yc && xp <= yp) ? 1.0 : 0.0;
            }
        }
    }
}

void cross_below_inplace(double* x, double* y, double* out, idx_t ns, idx_t nt) {
    #pragma omp parallel for num_threads(g_num_threads)
    for (idx_t s = 0; s < ns; ++s) {
        double* xs = x + s * nt;
        double* ys = y + s * nt;
        double* o = out + s * nt;
        o[0] = NAN_VAL;
        for (idx_t t = 1; t < nt; ++t) {
            double xc = xs[t], yc = ys[t], xp = xs[t - 1], yp = ys[t - 1];
            if (!is_valid(xc) || !is_valid(yc) || !is_valid(xp) || !is_valid(yp)) {
                o[t] = NAN_VAL;
            } else {
                o[t] = (xc < yc && xp >= yp) ? 1.0 : 0.0;
            }
        }
    }
}

// ============================================================
// ============================================================

void abs_inplace(double* d, double* o, idx_t n) {
    #pragma omp parallel for num_threads(g_num_threads)
    for (idx_t i = 0; i < n; ++i) o[i] = std::abs(d[i]);
}

void log_inplace(double* d, double* o, idx_t n) {
    #pragma omp parallel for num_threads(g_num_threads)
    for (idx_t i = 0; i < n; ++i) o[i] = (d[i] > 0) ? std::log(d[i]) : NAN_VAL;
}

void sqrt_inplace(double* d, double* o, idx_t n) {
    #pragma omp parallel for num_threads(g_num_threads)
    for (idx_t i = 0; i < n; ++i) o[i] = (d[i] >= 0) ? std::sqrt(d[i]) : NAN_VAL;
}

void sign_inplace(double* d, double* o, idx_t n) {
    #pragma omp parallel for num_threads(g_num_threads)
    for (idx_t i = 0; i < n; ++i) {
        if (!is_valid(d[i])) o[i] = NAN_VAL;
        else o[i] = (d[i] > 0) ? 1.0 : (d[i] < 0 ? -1.0 : 0.0);
    }
}

void neg_inplace(double* d, double* o, idx_t n) {
    #pragma omp parallel for num_threads(g_num_threads)
    for (idx_t i = 0; i < n; ++i) o[i] = -d[i];
}

void relu_inplace(double* d, double* o, idx_t n) {
    #pragma omp parallel for num_threads(g_num_threads)
    for (idx_t i = 0; i < n; ++i) o[i] = is_valid(d[i]) ? std::max(0.0, d[i]) : NAN_VAL;
}

void neg_relu_inplace(double* d, double* o, idx_t n) {
    #pragma omp parallel for num_threads(g_num_threads)
    for (idx_t i = 0; i < n; ++i) o[i] = is_valid(d[i]) ? std::min(0.0, d[i]) : NAN_VAL;
}

void power_inplace(double* x, double scalar, double* out, idx_t n) {
    #pragma omp parallel for num_threads(g_num_threads)
    for (idx_t i = 0; i < n; ++i) out[i] = is_valid(x[i]) ? std::pow(x[i], scalar) : NAN_VAL;
}

void max_inplace(double* x, double* y, double* out, idx_t n) {
    #pragma omp parallel for num_threads(g_num_threads)
    for (idx_t i = 0; i < n; ++i) out[i] = (!is_valid(x[i]) || !is_valid(y[i])) ? NAN_VAL : std::max(x[i], y[i]);
}

void min_inplace(double* x, double* y, double* out, idx_t n) {
    #pragma omp parallel for num_threads(g_num_threads)
    for (idx_t i = 0; i < n; ++i) out[i] = (!is_valid(x[i]) || !is_valid(y[i])) ? NAN_VAL : std::min(x[i], y[i]);
}

void add_inplace(double* x, double* y, double* out, idx_t n) {
    #pragma omp parallel for num_threads(g_num_threads)
    for (idx_t i = 0; i < n; ++i) out[i] = x[i] + y[i];
}

void sub_inplace(double* x, double* y, double* out, idx_t n) {
    #pragma omp parallel for num_threads(g_num_threads)
    for (idx_t i = 0; i < n; ++i) out[i] = x[i] - y[i];
}

void mul_inplace(double* x, double* y, double* out, idx_t n) {
    #pragma omp parallel for num_threads(g_num_threads)
    for (idx_t i = 0; i < n; ++i) out[i] = x[i] * y[i];
}

void div_inplace(double* x, double* y, double* out, idx_t n) {
    #pragma omp parallel for num_threads(g_num_threads)
    for (idx_t i = 0; i < n; ++i) {
        if (y[i] != 0) {
            out[i] = x[i] / y[i];
        } else if (x[i] > 0) {
            out[i] = std::numeric_limits<double>::infinity();
        } else if (x[i] < 0) {
            out[i] = -std::numeric_limits<double>::infinity();
        } else {
            out[i] = NAN_VAL;
        }
    }
}

void logic_and_inplace(double* x, double* y, double* out, idx_t n) {
    #pragma omp parallel for num_threads(g_num_threads)
    for (idx_t i = 0; i < n; ++i) {
        if (!is_valid(x[i]) || !is_valid(y[i])) out[i] = NAN_VAL;
        else out[i] = (x[i] != 0 && y[i] != 0) ? 1.0 : 0.0;
    }
}

void logic_or_inplace(double* x, double* y, double* out, idx_t n) {
    #pragma omp parallel for num_threads(g_num_threads)
    for (idx_t i = 0; i < n; ++i) {
        if (!is_valid(x[i]) || !is_valid(y[i])) out[i] = NAN_VAL;
        else out[i] = (x[i] != 0 || y[i] != 0) ? 1.0 : 0.0;
    }
}

void logic_not_inplace(double* x, double* out, idx_t n) {
    #pragma omp parallel for num_threads(g_num_threads)
    for (idx_t i = 0; i < n; ++i) {
        if (!is_valid(x[i])) out[i] = NAN_VAL;
        else out[i] = (x[i] == 0) ? 1.0 : 0.0;
    }
}

std::string convert_formula_syntax(const std::string& formula) {
    std::string s = formula;
    // 1. Remove comments (#...)
    if (s.find('#') != std::string::npos) {
        s = std::regex_replace(s, std::regex(R"(#.*)"), "");
    }

    // 2. Normalize factors access: factors ['name'] -> factors['name']
    // Allow spaces before [, inside [], around quotes
    // factors\s*\[\s*['"]\s*(\w+)\s*['"]\s*\] -> _$1_
    s = std::regex_replace(s, std::regex(R"(factors\s*\[\s*['"]\s*(\w+)\s*['"]\s*\])"), "_$1_");

    // 3. Handle .rolling(window=n).mean() -> ts_mean(..., n)
    // Map: .rolling(w).mean() -> ts_mean(..., w)
    // Map: .rolling(window=w).mean() -> ts_mean(..., w)
    // To implement THIS via regex replace is tricky because we need to wrap the PREVIOUS TERM.
    // "factors['x'].rolling(20).mean()" -> "ts_mean(factors['x'], 20)"
    // This requires identifying the "caller" object.
    // If the caller is simple (factors[...] or alphanumeric), it's easy.
    // If it's complex ( func(...) ), regex capture group 1 needs to be balanced... regex can't do balanced.
    // BUT we can handle the common case: factors['...'] or simple var.
    // Let's tackle the specific failure cases first (factors['...'].rolling...).
    // factors\['(\w+)'\]\.rolling\((\w+=)?(\d+)\)\.(\w+)\(\)
    
    // Pattern 1: factors['x'].rolling(w).op()
    // We already converted factors to _x_. So look for _x_.rolling...
    // Or just generic: "([\w_]+)\.rolling\(.*\)\.(\w+)\(\)"
    
    // Let's support: (simple_term).rolling(n).mean()
    // simple_term = _\w+_
    // op = mean, sum, std, var, max, min, rank...
    
    // Replace: (_\w+_)\.rolling\((?:window=)?(\d+)\)\.(\w+)\(\) -> ts_$3($1, $2)
    // Note: pandas .mean() -> ts_mean, .sum() -> ts_sum, .std() -> ts_std_dev
    
    // We need to loop this because there might be multiple or nested (not supporting nested rolling for now)
    
    // .rolling(w).mean()
    {
        std::regex r_roll(R"((_\w+_)\.rolling\((?:window=)?(\d+)\)\.(\w+)\(\))");
        auto callback = [](std::smatch m) {
            std::string obj = m[1];
            std::string win = m[2];
            std::string op = m[3];
            if (op == "mean") return "ts_mean(" + obj + ", " + win + ")";
            if (op == "sum") return "ts_sum(" + obj + ", " + win + ")";
            if (op == "std") return "ts_std_dev(" + obj + ", " + win + ")";
            if (op == "var") return "ts_var(" + obj + ", " + win + ")"; // ts_var maybe not exist?
            if (op == "max") return "ts_max(" + obj + ", " + win + ")"; // ts_max -> ts_arg_max? No, ts_max is not in my list? 
            // My list: ts_mean, ts_sum, ts_std_dev, ts_rank, ts_delay, ts_delta...
            // I have max/min (binary). Do I have ts_max/ts_min (rolling)? 
            // Checking: ts_arg_max, ts_arg_min.
            // I DO NOT seem to have generic ts_max/ts_min in the parsing list! 
            // Wait, standard ts_max/ts_min are missing? 
            // Let's check cppscore.cpp again.
            // ...
            // If they are missing, I can't support them easily.
            // But looking at failures, it's mostly .mean().
            return "ts_" + op + "(" + obj + ", " + win + ")"; 
        };
        // C++ std::regex_replace doesn't support callback. 
        // We have to iterate.
        // Or just hardcode common ops.
        
        // Let's do a few passes for common ops.
        s = std::regex_replace(s, std::regex(R"((_\w+_)\.rolling\((?:window=)?(\d+)\)\.mean\(\))"), "ts_mean($1, $2)");
        s = std::regex_replace(s, std::regex(R"((_\w+_)\.rolling\((?:window=)?(\d+)\)\.sum\(\))"), "ts_sum($1, $2)");
        s = std::regex_replace(s, std::regex(R"((_\w+_)\.rolling\((?:window=)?(\d+)\)\.std\(\))"), "ts_std_dev($1, $2)");
        s = std::regex_replace(s, std::regex(R"((_\w+_)\.rolling\((?:window=)?(\d+)\)\.max\(\))"), "ts_max($1, $2)");
        s = std::regex_replace(s, std::regex(R"((_\w+_)\.rolling\((?:window=)?(\d+)\)\.min\(\))"), "ts_min($1, $2)");
        s = std::regex_replace(s, std::regex(R"((_\w+_)\.rolling\((?:window=)?(\d+)\)\.rank\(\))"), "ts_rank($1, $2)");
    }
    
    return s;
}

// ============================================================
// ============================================================

class ScoreEngine {
public:
    ScoreEngine(idx_t ns, idx_t nt) : ns_(ns), nt_(nt), max_bufs_per_thread_(16) {
        init_thread_buffers(1);
    }

    void set_num_threads(int n) { g_num_threads = std::max(1, n); }
    
    void set_batch_parallel(int n) { 
        g_batch_parallel = std::max(1, std::min(n, 16));
        init_thread_buffers(g_batch_parallel);
    }
    
    void set_max_memory_mb(int mb) {
        idx_t bytes_per_buf = ns_ * nt_ * sizeof(double);
        max_bufs_per_thread_ = std::max(8, (int)(mb * 1024 * 1024 / bytes_per_buf / g_batch_parallel));
    }
    
    double get_memory_usage_mb() const {
        size_t total = 0;
        for (const auto& tb : thread_bufs_) total += tb.size() * ns_ * nt_ * sizeof(double);
        return total / (1024.0 * 1024.0);
    }

    void register_factor(const std::string& name, py::array_t<double> arr) {
        auto buf = arr.request();
        if (buf.ndim != 2) throw std::runtime_error("Factor must be 2D");
        factors_[name] = static_cast<double*>(buf.ptr);
    }

    py::array_t<double> evaluate(const std::string& formula) {
        return evaluate_impl(formula, 0);
    }

    std::vector<py::array_t<double>> batch_evaluate(const std::vector<std::string>& fs) {
        std::vector<py::array_t<double>> res; res.reserve(fs.size());
        for (const auto& f : fs) res.push_back(evaluate_impl(f, 0));
        return res;
    }
    
    std::vector<py::array_t<double>> batch_evaluate_parallel(const std::vector<std::string>& fs) {
        int nf = (int)fs.size();
        
        std::vector<py::array_t<double>> res(nf);
        std::vector<double*> out_ptrs(nf);
        std::vector<std::string> converted(nf);
        
        for (int i = 0; i < nf; ++i) {
            res[i] = py::array_t<double>({ns_, nt_});
            out_ptrs[i] = static_cast<double*>(res[i].request().ptr);
            converted[i] = convert_formula_syntax(fs[i]);
        }
        
        int par = std::min(g_batch_parallel, nf);
        py::gil_scoped_release release;
        
        #pragma omp parallel for schedule(dynamic) num_threads(par)
        for (int i = 0; i < nf; ++i) {
            int tid = omp_get_thread_num();
            buf_idx_[tid] = 0;
            try {
                if (!parse(converted[i], out_ptrs[i], tid)) {
                    // Parse returned false (graceful failure)
                    std::fill(out_ptrs[i], out_ptrs[i] + ns_ * nt_, NAN_VAL);
                }
            } catch (...) {
                // Catch ANY exception (e.g. invalid_argument, out_of_range) to prevent process termination
                // In OpenMP, uncaught exceptions trigger std::terminate()
                std::fill(out_ptrs[i], out_ptrs[i] + ns_ * nt_, NAN_VAL);
            }
        }
        
        return res;
    }

private:
    idx_t ns_, nt_;
    std::unordered_map<std::string, double*> factors_;
    std::vector<std::vector<std::vector<double>>> thread_bufs_;
    std::vector<int> buf_idx_;
    int max_bufs_per_thread_;
    bool legacy_kernel_guard_ = false;

    static std::string trim_copy(std::string s) {
        while (!s.empty() && s.front() == ' ') s = s.substr(1);
        while (!s.empty() && s.back() == ' ') s.pop_back();
        return s;
    }

    static size_t find_top_level_comma(const std::string& s) {
        int paren = 0;
        int bracket = 0;
        for (size_t i = 0; i < s.size(); ++i) {
            if (s[i] == '(') ++paren;
            else if (s[i] == ')') --paren;
            else if (s[i] == '[') ++bracket;
            else if (s[i] == ']') --bracket;
            else if (s[i] == ',' && paren == 0 && bracket == 0) return i;
        }
        return std::string::npos;
    }
    
    void init_thread_buffers(int num_threads) {
        thread_bufs_.resize(num_threads);
        buf_idx_.resize(num_threads, 0);
        for (int t = 0; t < num_threads; ++t) {
            thread_bufs_[t].resize(8);
            for (auto& b : thread_bufs_[t]) b.resize(ns_ * nt_);
        }
    }

    double* get_buf(int tid) {
        auto& bufs = thread_bufs_[tid];
        int& idx = buf_idx_[tid];
        if (idx >= (int)bufs.size()) {
            bufs.emplace_back(ns_ * nt_);
        }
        return bufs[idx++].data();
    }
    
    py::array_t<double> evaluate_impl(const std::string& formula, int tid) {
        std::string conv = convert_formula_syntax(formula);
        auto result = py::array_t<double>({ns_, nt_});
        double* out = static_cast<double*>(result.request().ptr);
        buf_idx_[tid] = 0;
        try {
            if (!parse(conv, out, tid)) {
                std::fill(out, out + ns_ * nt_, NAN_VAL);
            }
        } catch (...) {
            // Similarly catch exceptions for single evaluation, though PyBind11 usually handles them,
            // we want to be safe and return NaN for "bad" formulas as requested.
            std::fill(out, out + ns_ * nt_, NAN_VAL);
        }
        return result;
    }

    bool parse(const std::string& e, double* out, int tid) {
        std::smatch m;
        idx_t n = ns_ * nt_;

        // Strip whitespace
        std::string expr = e;
        while (!expr.empty() && expr.front() == ' ') expr = expr.substr(1);
        while (!expr.empty() && expr.back() == ' ') expr.pop_back();
        
        // Handle outer parentheses
        if (expr.size() >= 2 && expr.front() == '(' && expr.back() == ')') {
            int paren = 0;
            bool all_wrapped = true;
            for (size_t i = 0; i < expr.size() - 1; ++i) {
                if (expr[i] == '(') paren++;
                else if (expr[i] == ')') paren--;
                if (paren == 0) { all_wrapped = false; break; }
            }
            if (all_wrapped) {
                return parse(expr.substr(1, expr.size() - 2), out, tid);
            }
        }

        // ============================================================
        // 1. Split by Logic Operators (Low Precedence): & (and), | (or)
        // ============================================================
        for (char op : {'|', '&'}) {
            int paren = 0, pos = -1;
            for (int i = (int)expr.size() - 1; i >= 0; --i) {
                if (expr[i] == ')') paren++;
                else if (expr[i] == '(') paren--;
                else if (paren == 0 && expr[i] == op) { pos = i; break; }
            }
            if (pos > 0 && pos < (int)expr.size() - 1) {
                std::string left = expr.substr(0, pos), right = expr.substr(pos + 1);
                double* d1 = get_buf(tid); if (!parse(left, d1, tid)) continue;
                double* d2 = get_buf(tid); if (!parse(right, d2, tid)) continue;
                if (op == '&') logic_and_inplace(d1, d2, out, n);
                else logic_or_inplace(d1, d2, out, n);
                return true;
            }
        }

        // ============================================================
        // 2. Split by Comparison Operators: >, <, >=, <=, ==, !=
        // ============================================================
        std::vector<std::string> cmp_ops = {">=", "<=", "!=", "==", ">", "<"};
        for (const auto& cmp_op : cmp_ops) {
            size_t pos = std::string::npos;
            int paren = 0;
            for (int i = (int)expr.size() - 1; i >= 0; --i) {
                if (expr[i] == ')') paren++;
                else if (expr[i] == '(') paren--;
                else if (paren == 0 && i + (int)cmp_op.size() <= (int)expr.size() &&
                         expr.substr(i, cmp_op.size()) == cmp_op) {
                    pos = i; break;
                }
            }
            if (pos != std::string::npos && pos > 0 && pos + cmp_op.size() < expr.size()) {
                std::string left = expr.substr(0, pos);
                std::string right = expr.substr(pos + cmp_op.size());
                double* d1 = get_buf(tid); if (!parse(left, d1, tid)) continue;
                double* d2 = get_buf(tid); if (!parse(right, d2, tid)) continue;
                #pragma omp parallel for num_threads(g_num_threads)
                for (idx_t i = 0; i < n; ++i) {
                    if (!is_valid(d1[i]) || !is_valid(d2[i])) { out[i] = NAN_VAL; continue; }
                    if (cmp_op == ">") out[i] = (d1[i] > d2[i]) ? 1.0 : 0.0;
                    else if (cmp_op == "<") out[i] = (d1[i] < d2[i]) ? 1.0 : 0.0;
                    else if (cmp_op == ">=") out[i] = (d1[i] >= d2[i]) ? 1.0 : 0.0;
                    else if (cmp_op == "<=") out[i] = (d1[i] <= d2[i]) ? 1.0 : 0.0;
                    else if (cmp_op == "==") out[i] = (d1[i] == d2[i]) ? 1.0 : 0.0;
                    else if (cmp_op == "!=") out[i] = (d1[i] != d2[i]) ? 1.0 : 0.0;
                }
                return true;
            }
        }

        // ============================================================
        // 3. Split by Arithmetic Operators: +, -, *, /, ** (Power)
        // ============================================================
        // Check for ** first? No, ** binds tighter, so it's split LATER in top-down.
        // But we need to check for it in the loop logic?
        // Actually simplest is to handle ** separately or treat it as an operator?
        // Since ** is 2 chars, the single char loop doesn't fit well.
        // Also it is right associative usually? Python is right associative: 2**3**4 = 2**(3**4).
        // But left-associative for simplicty is ok for now unless nested.
        
        // Let's stick to standard precedence layer.
        // We already have +, -, *, / handling.
        // Let's add ** support as a separate layer AFTER key arithmetic but BEFORE function calls.
        // Actually, scan for + - first (lowest), then * / (medium), then ** (high).
        // My code already has + - * / in one loop.
        // I should separate them or ensure priority.
        // Standard precedence: (+, -) < (*, /) < (**)
        // So split by (+, -) first. If found, return.
        // Then split by (*, /). If found, return.
        // Then split by (**).
        
        // 3a. + and -
        for (char op : {'+', '-'}) {
            int paren = 0, pos = -1;
            for (int i = (int)expr.size() - 1; i >= 0; --i) {
                if (expr[i] == ')') paren++;
                else if (expr[i] == '(') paren--;
                else if (paren == 0 && expr[i] == op) {
                    if ((i > 0 && (expr[i - 1] == 'e' || expr[i - 1] == 'E')) &&
                        i + 1 < (int)expr.size() &&
                        ((expr[i + 1] >= '0' && expr[i + 1] <= '9') || expr[i + 1] == '.')) {
                        continue;
                    }
                    pos = i; break;
                }
            }
            if (pos > 0 && pos < (int)expr.size() - 1) {
                // Check unary minus
                bool is_unary = false;
                if (op == '-') {
                    int prev_idx = pos - 1;
                    while (prev_idx >= 0 && expr[prev_idx] == ' ') prev_idx--;
                    if (prev_idx < 0 || expr[prev_idx] == '(' || expr[prev_idx] == ',' || 
                        expr[prev_idx] == '+' || expr[prev_idx] == '-' || expr[prev_idx] == '*' || expr[prev_idx] == '/'
                        || expr[prev_idx] == '&' || expr[prev_idx] == '|' || expr[prev_idx] == '>' || expr[prev_idx] == '<' || expr[prev_idx] == '='
                        || expr[prev_idx] == 'e' || expr[prev_idx] == 'E') {
                        is_unary = true;
                    }
                }
                if (is_unary) continue;

                std::string left = expr.substr(0, pos), right = expr.substr(pos + 1);
                double* d1 = get_buf(tid); if (!parse(left, d1, tid)) continue;
                double* d2 = get_buf(tid); if (!parse(right, d2, tid)) continue;
                if (op == '+') add_inplace(d1, d2, out, n);
                else sub_inplace(d1, d2, out, n);
                return true;
            }
        }

        // 3b. * and /
        for (char op : {'*', '/'}) {
            int paren = 0, pos = -1;
            // * and / are left associative, so scan from right to find the LAST operator to be the split point?
            // Yes. a * b / c -> (a * b) / c. Split at /.
            for (int i = (int)expr.size() - 1; i >= 0; --i) {
                if (expr[i] == ')') paren++;
                else if (expr[i] == '(') paren--;
                else if (paren == 0 && expr[i] == op) {
                     // ** check: if we found *, check if it is part of **
                     if (op == '*') {
                         bool is_pow = false;
                         if (i > 0 && expr[i-1] == '*') is_pow = true;
                         if (i < expr.size()-1 && expr[i+1] == '*') is_pow = true;
                         if (is_pow) continue;
                     }
                     pos = i; break;
                }
            }
            if (pos > 0 && pos < (int)expr.size() - 1) {
                std::string left = expr.substr(0, pos), right = expr.substr(pos + 1);
                double* d1 = get_buf(tid); if (!parse(left, d1, tid)) continue;
                double* d2 = get_buf(tid); if (!parse(right, d2, tid)) continue;
                if (op == '*') mul_inplace(d1, d2, out, n);
                else div_inplace(d1, d2, out, n);
                return true;
            }
        }
        
        // 3c. ** (Power) - Right associative usually? a ** b ** c -> a ** (b ** c)
        // Scan from LEFT to find the first **? a ** b -> split at **.
        // If a ** b ** c, scan from left: split at first **, right part is b ** c.
        // Yes.
        {
            int paren = 0, pos = -1;
            for (int i = 0; i < (int)expr.size() - 1; ++i) {
                if (expr[i] == '(') paren++;
                else if (expr[i] == ')') paren--;
                else if (paren == 0 && expr[i] == '*' && expr[i+1] == '*') {
                    pos = i; break;
                }
            }
            if (pos > 0 && pos < (int)expr.size() - 2) {
                std::string left = expr.substr(0, pos), right = expr.substr(pos + 2);
                if (left.empty() || right.empty()) return false;
                
                // Special case: right is a number? call power_inplace optimized?
                // Or just generic power(d1, d2) (need to implement vector-vector power)
                // We have power_inplace(vector, scalar) but maybe not vector-vector.
                // Let's implement vector-vector power inplace locally here or assume power(v, s) most common.
                // Python ** supports vector ** vector.
                
                double* d1 = get_buf(tid); if (!parse(left, d1, tid)) return false;
                
                // Try to parse right as scalar first for optimization
                try {
                    double scalar = std::stod(right);
                    power_inplace(d1, scalar, out, n);
                    return true;
                } catch(...) {}

                // Fallback to vector-vector power (need to implement it or reuse generic?)
                // Since I haven't implemented vector-vector pow, I'll add logic or wrapper.
                // Let's add a quick loop here.
                double* d2 = get_buf(tid); if (!parse(right, d2, tid)) return false;
                #pragma omp parallel for num_threads(g_num_threads)
                for(idx_t k=0; k<n; ++k) {
                    if(is_valid(d1[k]) && is_valid(d2[k])) out[k] = std::pow(d1[k], d2[k]);
                    else out[k] = NAN_VAL;
                }
                return true;
            }
        }



        // ============================================================
        // 4. Aliases (shift, etc.)
        // ============================================================
        // shift(x, n) or x.shift(n)
        std::regex shift_re(R"((?:shift\s*\(\s*(.+)\s*,\s*(\d+)\s*\)|(.+)\.shift\s*\(\s*(\d+)\s*\)))");
        if (std::regex_match(expr, m, shift_re)) {
            // match 1,2 for shift(x,n) OR 3,4 for x.shift(n)
            std::string inner = m[1].matched ? m[1].str() : m[3].str();
            int w = std::stoi(m[2].matched ? m[2].str() : m[4].str());
            double* d = get_buf(tid); if (!parse(inner, d, tid)) return false;
            ts_delay_inplace(d, out, ns_, nt_, w);
            return true;
        }

        // pct_change(x, n) -> (x - shift(x,n)) / shift(x,n) = x/shift - 1
        std::regex pct_re(R"(pct_change\s*\(\s*(.+)\s*,\s*(\d+)\s*\))");
        if (std::regex_match(expr, m, pct_re)) {
            std::string inner = m[1]; int w = std::stoi(m[2].str());
            // Calculate x
            double* dx = get_buf(tid); if (!parse(inner, dx, tid)) return false;
            
            // Calculate shift(x, n) reuse same input buffer if possible or copy? 
            // We need x for both numerator and denominator logic, so let's copy x to compute shift.
            // But dx is already computed. 
            // result = dx / delay(dx) - 1
            
            double* d_delay_src = get_buf(tid);
            double* d_delay = get_buf(tid);
            std::copy(dx, dx + n, d_delay_src);
            ts_delay_inplace(d_delay_src, d_delay, ns_, nt_, w);
            
            #pragma omp parallel for num_threads(g_num_threads)
            for (idx_t i = 0; i < n; ++i) {
                 if (is_valid(dx[i]) && is_valid(d_delay[i]) && d_delay[i] != 0) {
                     out[i] = dx[i] / d_delay[i] - 1.0;
                 } else {
                     out[i] = NAN_VAL;
                 }
            }
            return true;
        }

        // ============================================================
        // 5. Unary Operators (-, ~)
        // ============================================================
        // Unary Minus
        std::regex neg1(R"(-\s*(.+))");
        if (std::regex_match(expr, m, neg1)) {
            double* d = get_buf(tid); if (!parse(m[1].str(), d, tid)) return false;
            neg_inplace(d, out, n); return true;
        }
        // Bitwise Not
        std::regex not1(R"(~\s*(.+))");
        if (std::regex_match(expr, m, not1)) {
            double* d = get_buf(tid); if (!parse(m[1].str(), d, tid)) return false;
            logic_not_inplace(d, out, n); return true;
        }

        // ============================================================
        // 6. Function Calls
        // ============================================================
        std::regex ts1(R"((ts_mean|ts_sum|ts_std_dev|ts_std|ts_max|ts_min|ts_rank|ts_delay|ts_delta|ts_slope|ts_intercept|ts_decay_linear|ts_arg_max|ts_arg_min|ts_zscore|ts_trend_r2)\s*\(\s*(.+)\s*,\s*(\d+)\s*\))");
        if (std::regex_match(expr, m, ts1)) {
            std::string op = m[1], inner = m[2]; int w = std::stoi(m[3].str());
            double* d = get_buf(tid); if (!parse(inner, d, tid)) return false;
            if (op == "ts_mean") {
                if (legacy_kernel_guard_) ts_mean_inplace(d, out, ns_, nt_, w);
                else ts_mean_dispatch(d, out, ns_, nt_, w);
            } else if (op == "ts_sum") {
                if (legacy_kernel_guard_) ts_sum_inplace(d, out, ns_, nt_, w);
                else ts_sum_dispatch(d, out, ns_, nt_, w);
            } else if (op == "ts_std_dev" || op == "ts_std") {
                ts_std_inplace(d, out, ns_, nt_, w);
            }
            else if (op == "ts_max") ts_max_inplace(d, out, ns_, nt_, w);
            else if (op == "ts_min") ts_min_inplace(d, out, ns_, nt_, w);
            else if (op == "ts_rank") ts_rank_inplace(d, out, ns_, nt_, w);
            else if (op == "ts_delay") ts_delay_inplace(d, out, ns_, nt_, w);
            else if (op == "ts_delta") ts_delta_inplace(d, out, ns_, nt_, w);
            else if (op == "ts_slope") ts_slope_inplace(d, out, ns_, nt_, w);
            else if (op == "ts_intercept") ts_intercept_inplace(d, out, ns_, nt_, w);
            else if (op == "ts_decay_linear") ts_decay_linear_inplace(d, out, ns_, nt_, w);
            else if (op == "ts_arg_max") ts_arg_max_inplace(d, out, ns_, nt_, w);
            else if (op == "ts_arg_min") ts_arg_min_inplace(d, out, ns_, nt_, w);
            else if (op == "ts_zscore") ts_zscore_inplace(d, out, ns_, nt_, w);
            else if (op == "ts_trend_r2") ts_trend_r2_inplace(d, out, ns_, nt_, w);
            else return false;
            return true;
        }

        std::regex ts_corr_re(R"(ts_corr\s*\(\s*(.+)\s*,\s*(.+)\s*,\s*(\d+)\s*\))");
        if (std::regex_match(expr, m, ts_corr_re)) {
            std::string full_args = expr.substr(expr.find('(') + 1);
            full_args = full_args.substr(0, full_args.rfind(')'));
            int paren = 0, comma1 = -1, comma2 = -1;
            for (int i = 0; i < (int)full_args.size(); ++i) {
                if (full_args[i] == '(') paren++;
                else if (full_args[i] == ')') paren--;
                else if (paren == 0 && full_args[i] == ',') {
                    if (comma1 < 0) comma1 = i;
                    else if (comma2 < 0) { comma2 = i; break; }
                }
            }
            if (comma1 > 0 && comma2 > comma1) {
                std::string arg1 = full_args.substr(0, comma1);
                std::string arg2 = full_args.substr(comma1 + 1, comma2 - comma1 - 1);
                std::string arg3 = full_args.substr(comma2 + 1);
                while (!arg1.empty() && arg1.back() == ' ') arg1.pop_back();
                while (!arg2.empty() && arg2.front() == ' ') arg2 = arg2.substr(1);
                while (!arg2.empty() && arg2.back() == ' ') arg2.pop_back();
                while (!arg3.empty() && arg3.front() == ' ') arg3 = arg3.substr(1);
                double* d1 = get_buf(tid); if (!parse(arg1, d1, tid)) return false;
                double* d2 = get_buf(tid); if (!parse(arg2, d2, tid)) return false;
                int w = std::stoi(arg3);
                ts_corr_inplace(d1, d2, out, ns_, nt_, w);
                return true;
            }
        }

        std::regex cs1(R"((cs_rank|cs_zscore|cs_minmax)\s*\(\s*(.+)\s*\))");
        if (std::regex_match(expr, m, cs1)) {
            std::string op = m[1], inner = m[2];
            double* d = get_buf(tid);
            bool prev_guard = legacy_kernel_guard_;
            if (op == "cs_rank") legacy_kernel_guard_ = true;
            bool ok = parse(inner, d, tid);
            legacy_kernel_guard_ = prev_guard;
            if (!ok) return false;
            if (op == "cs_rank") cs_rank_inplace(d, out, ns_, nt_);
            else if (op == "cs_zscore") cs_zscore_inplace(d, out, ns_, nt_);
            else if (op == "cs_minmax") cs_minmax_inplace(d, out, ns_, nt_);
            else return false;
            return true;
        }

        // ensemble_rank: ensemble_rank([expr1, expr2, ...], [w1, w2, ...])
        if (expr.find("ensemble_rank") == 0) {
            size_t first_bracket = expr.find('[');
            if (first_bracket == std::string::npos) return false;
            
            int bracket_count = 0;
            size_t first_list_end = std::string::npos;
            for (size_t i = first_bracket; i < expr.size(); ++i) {
                if (expr[i] == '[') bracket_count++;
                else if (expr[i] == ']') {
                    bracket_count--;
                    if (bracket_count == 0) { first_list_end = i; break; }
                }
            }
            if (first_list_end == std::string::npos) return false;
            
            std::string factors_list = expr.substr(first_bracket + 1, first_list_end - first_bracket - 1);
            
            size_t second_bracket = expr.find('[', first_list_end);
            if (second_bracket == std::string::npos) return false;
            size_t second_list_end = expr.find(']', second_bracket);
            if (second_list_end == std::string::npos) return false;
            
            std::string weights_str = expr.substr(second_bracket + 1, second_list_end - second_bracket - 1);
            
            std::vector<double> weights;
            std::stringstream wss(weights_str);
            std::string wtoken;
            while (std::getline(wss, wtoken, ',')) {
                while (!wtoken.empty() && wtoken.front() == ' ') wtoken = wtoken.substr(1);
                while (!wtoken.empty() && wtoken.back() == ' ') wtoken.pop_back();
                if (!wtoken.empty()) weights.push_back(std::stod(wtoken));
            }
            
            std::vector<std::string> factor_exprs;
            int paren = 0, bracket = 0;
            std::string current_expr;
            for (size_t i = 0; i < factors_list.size(); ++i) {
                char c = factors_list[i];
                if (c == '(') paren++;
                else if (c == ')') paren--;
                else if (c == '[') bracket++;
                else if (c == ']') bracket--;
                
                if (c == ',' && paren == 0 && bracket == 0) {
                    while (!current_expr.empty() && current_expr.front() == ' ') current_expr = current_expr.substr(1);
                    while (!current_expr.empty() && current_expr.back() == ' ') current_expr.pop_back();
                    if (!current_expr.empty()) factor_exprs.push_back(current_expr);
                    current_expr.clear();
                } else {
                    current_expr += c;
                }
            }
            while (!current_expr.empty() && current_expr.front() == ' ') current_expr = current_expr.substr(1);
            while (!current_expr.empty() && current_expr.back() == ' ') current_expr.pop_back();
            if (!current_expr.empty()) factor_exprs.push_back(current_expr);
            
            if (factor_exprs.size() != weights.size() || factor_exprs.empty()) return false;
            
            idx_t n = ns_ * nt_;
            std::fill(out, out + n, 0.0);
            
            for (size_t k = 0; k < factor_exprs.size(); ++k) {
                double* factor_result = get_buf(tid);
                if (!parse(factor_exprs[k], factor_result, tid)) return false;
                double w = weights[k];
                #pragma omp parallel for num_threads(g_num_threads)
                for (idx_t i = 0; i < n; ++i) {
                    if (is_valid(factor_result[i]) && is_valid(out[i])) {
                        out[i] += factor_result[i] * w;
                    } else if (!is_valid(factor_result[i])) {
                    }
                }
            }
            
            double* temp = get_buf(tid);
            std::copy(out, out + n, temp);
            cs_rank_inplace(temp, out, ns_, nt_);
            return true;
        }

        // normalize
        std::regex norm(R"(normalize\s*\(\s*(.+?)(?:\s*,\s*useStd\s*=\s*(True|False))?\s*\))");
        if (std::regex_match(expr, m, norm)) {
            std::string inner = m[1];
            bool use_std = m[2].matched && m[2].str() == "True";
            double* d = get_buf(tid); if (!parse(inner, d, tid)) return false;
            normalize_inplace(d, out, ns_, nt_, use_std);
            return true;
        }

        std::regex un1(R"((abs|log|sqrt|sign|relu|neg_relu)\s*\(\s*(.+)\s*\))");
        if (std::regex_match(expr, m, un1)) {
            std::string op = m[1], inner = m[2];
            double* d = get_buf(tid); if (!parse(inner, d, tid)) return false;
            if (op == "abs") abs_inplace(d, out, n);
            else if (op == "log") log_inplace(d, out, n);
            else if (op == "sqrt") sqrt_inplace(d, out, n);
            else if (op == "sign") sign_inplace(d, out, n);
            else if (op == "relu") relu_inplace(d, out, n);
            else if (op == "neg_relu") neg_relu_inplace(d, out, n);
            else return false;
            return true;
        }

        // power(x, scalar)
        std::regex pow1(R"(power\s*\(\s*(.+)\s*,\s*([0-9.\-eE]+)\s*\))");
        if (std::regex_match(expr, m, pow1)) {
            double* d = get_buf(tid); if (!parse(m[1].str(), d, tid)) return false;
            double scalar = std::stod(m[2].str());
            power_inplace(d, scalar, out, n);
            return true;
        }

        // signed_power(x, scalar)
        std::regex spow(R"(signed_power\s*\(\s*(.+)\s*,\s*([0-9.\-eE]+)\s*\))");
        if (std::regex_match(expr, m, spow)) {
            double* d = get_buf(tid); if (!parse(m[1].str(), d, tid)) return false;
            double scalar = std::stod(m[2].str());
            signed_power_inplace(d, scalar, out, n);
            return true;
        }

        // clip(x, lo, hi)
        std::regex clip_re(R"(clip\s*\(\s*(.+)\s*,\s*([0-9.\-eE]+)\s*,\s*([0-9.\-eE]+)\s*\))");
        if (std::regex_match(expr, m, clip_re)) {
            double* d = get_buf(tid); if (!parse(m[1].str(), d, tid)) return false;
            double lo = std::stod(m[2].str());
            double hi = std::stod(m[3].str());
            clip_inplace(d, lo, hi, out, n);
            return true;
        }

        // cs_winsorize(x, p)
        std::regex cswin(R"(cs_winsorize\s*\(\s*(.+)\s*,\s*([0-9.eE\-]+)\s*\))");
        if (std::regex_match(expr, m, cswin)) {
            double* d = get_buf(tid); if (!parse(m[1].str(), d, tid)) return false;
            double p = std::stod(m[2].str());
            cs_winsorize_inplace(d, out, ns_, nt_, p);
            return true;
        }

        // trend(buy_trigger, sell_trigger)
        std::regex trend_re(R"(trend\s*\(\s*(.+)\s*,\s*(.+)\s*\))");
        if (std::regex_match(expr, m, trend_re)) {
            std::string full_args = expr.substr(expr.find('(') + 1);
            full_args = full_args.substr(0, full_args.rfind(')'));
            int paren = 0, comma = -1;
            for (int i = 0; i < (int)full_args.size(); ++i) {
                if (full_args[i] == '(') paren++;
                else if (full_args[i] == ')') paren--;
                else if (paren == 0 && full_args[i] == ',') { comma = i; break; }
            }
            if (comma > 0) {
                std::string buy_str = full_args.substr(0, comma);
                std::string sell_str = full_args.substr(comma + 1);
                double* dbuy = get_buf(tid); if (!parse(buy_str, dbuy, tid)) return false;
                double* dsell = get_buf(tid); if (!parse(sell_str, dsell, tid)) return false;
                trend_inplace(dbuy, dsell, out, ns_, nt_);
                return true;
            }
        }

        // cross_above(x, y) / cross_below(x, y)
        std::regex cross_re(R"((cross_above|cross_below)\s*\(\s*(.+)\s*,\s*(.+)\s*\))");
        if (std::regex_match(expr, m, cross_re)) {
            std::string op = m[1];
            std::string full_args = expr.substr(expr.find('(') + 1);
            full_args = full_args.substr(0, full_args.rfind(')'));
            int paren = 0, comma = -1;
            for (int i = 0; i < (int)full_args.size(); ++i) {
                if (full_args[i] == '(') paren++;
                else if (full_args[i] == ')') paren--;
                else if (paren == 0 && full_args[i] == ',') { comma = i; break; }
            }
            if (comma > 0) {
                std::string x_str = full_args.substr(0, comma);
                std::string y_str = full_args.substr(comma + 1);
                double* dx = get_buf(tid); if (!parse(x_str, dx, tid)) return false;
                double* dy = get_buf(tid); if (!parse(y_str, dy, tid)) return false;
                if (op == "cross_above") cross_above_inplace(dx, dy, out, ns_, nt_);
                else cross_below_inplace(dx, dy, out, ns_, nt_);
                return true;
            }
        }

        std::regex where_re(R"(where\s*\(\s*(.+)\s*,\s*(.+)\s*,\s*(.+)\s*\))");
        if (std::regex_match(expr, m, where_re)) {
            std::string full_args = expr.substr(expr.find('(') + 1);
            full_args = full_args.substr(0, full_args.rfind(')'));
            int paren = 0, comma1 = -1, comma2 = -1;
            for (int i = 0; i < (int)full_args.size(); ++i) {
                if (full_args[i] == '(') paren++;
                else if (full_args[i] == ')') paren--;
                else if (paren == 0 && full_args[i] == ',') {
                    if (comma1 < 0) comma1 = i;
                    else if (comma2 < 0) { comma2 = i; break; }
                }
            }
            if (comma1 > 0 && comma2 > comma1) {
                std::string cond_str = full_args.substr(0, comma1);
                std::string x_str = full_args.substr(comma1 + 1, comma2 - comma1 - 1);
                std::string y_str = full_args.substr(comma2 + 1);
                while (!cond_str.empty() && cond_str.back() == ' ') cond_str.pop_back();
                while (!x_str.empty() && x_str.front() == ' ') x_str = x_str.substr(1);
                while (!x_str.empty() && x_str.back() == ' ') x_str.pop_back();
                while (!y_str.empty() && y_str.front() == ' ') y_str = y_str.substr(1);
                double* dcond = get_buf(tid); if (!parse(cond_str, dcond, tid)) return false;
                double* dx = get_buf(tid); if (!parse(x_str, dx, tid)) return false;
                double* dy = get_buf(tid); if (!parse(y_str, dy, tid)) return false;
                where_inplace(dcond, dx, dy, out, n);
                return true;
            }
        }

        // max/min
        std::regex bin1(R"((max|min)\s*\(\s*(.*)\s*\))");
        if (std::regex_match(expr, m, bin1)) {
            std::string op = m[1];
            std::string args = m[2].str();
            size_t comma = find_top_level_comma(args);
            if (comma == std::string::npos) return false;
            double* d1 = get_buf(tid); if (!parse(trim_copy(args.substr(0, comma)), d1, tid)) return false;
            double* d2 = get_buf(tid); if (!parse(trim_copy(args.substr(comma + 1)), d2, tid)) return false;
            if (op == "max") max_inplace(d1, d2, out, n);
            else min_inplace(d1, d2, out, n);
            return true;
        }





        std::regex fac1(R"(_(\w+)_)");
        if (std::regex_match(expr, m, fac1)) {
            auto it = factors_.find(m[1].str());
            if (it == factors_.end()) return false;
            std::copy(it->second, it->second + n, out);
            return true;
        }

        double v = 0.0;
        if (parse_full_double(expr, v)) {
            std::fill(out, out + n, v);
            return true;
        }

        return false;
    }
};


PYBIND11_MODULE(_formula_native, m) {
    m.doc() = "C++ Formula Score Engine (Optimized)";
    py::class_<ScoreEngine>(m, "ScoreEngine", py::module_local())
        .def(py::init<idx_t, idx_t>(), py::arg("nstocks"), py::arg("ntimes"))
        .def("set_num_threads", &ScoreEngine::set_num_threads)
        .def("set_batch_parallel", &ScoreEngine::set_batch_parallel)
        .def("set_max_memory_mb", &ScoreEngine::set_max_memory_mb)
        .def("get_memory_usage_mb", &ScoreEngine::get_memory_usage_mb)
        .def("register_factor", &ScoreEngine::register_factor)
        .def("evaluate", &ScoreEngine::evaluate)
        .def("batch_evaluate", &ScoreEngine::batch_evaluate)
        .def("batch_evaluate_parallel", &ScoreEngine::batch_evaluate_parallel);
    m.def("convert_formula", &convert_formula_syntax);
    m.def("set_operator_kernel_mode", [](const std::string& op, bool enabled) { set_operator_mode(op, enabled); });
    m.def("get_operator_kernel_mode", [](const std::string& op) { return get_operator_mode(op); });
    m.def("get_all_operator_kernel_modes", []() { return g_operator_optimized; });
    
    // ============================================================
    // ============================================================
    
    m.def("set_num_threads", [](int n) { g_num_threads = std::max(1, n); });
    m.def("get_num_threads", []() { return g_num_threads; });
    
    m.def("ts_mean", [](py::array_t<double> input, int window) {
        auto buf = input.request();
        if (buf.ndim != 2) throw std::runtime_error("Input must be 2D");
        idx_t ns = buf.shape[0], nt = buf.shape[1];
        auto result = py::array_t<double>({ns, nt});
        ts_mean_inplace(static_cast<double*>(buf.ptr), 
                        static_cast<double*>(result.request().ptr), ns, nt, window);
        return result;
    }, py::arg("input"), py::arg("window"), "Rolling mean (Stocks × Time)");
    
    m.def("ts_sum", [](py::array_t<double> input, int window) {
        auto buf = input.request();
        if (buf.ndim != 2) throw std::runtime_error("Input must be 2D");
        idx_t ns = buf.shape[0], nt = buf.shape[1];
        auto result = py::array_t<double>({ns, nt});
        ts_sum_inplace(static_cast<double*>(buf.ptr), 
                       static_cast<double*>(result.request().ptr), ns, nt, window);
        return result;
    }, py::arg("input"), py::arg("window"), "Rolling sum");
    
    m.def("ts_std", [](py::array_t<double> input, int window) {
        auto buf = input.request();
        if (buf.ndim != 2) throw std::runtime_error("Input must be 2D");
        idx_t ns = buf.shape[0], nt = buf.shape[1];
        auto result = py::array_t<double>({ns, nt});
        ts_std_inplace(static_cast<double*>(buf.ptr), 
                       static_cast<double*>(result.request().ptr), ns, nt, window);
        return result;
    }, py::arg("input"), py::arg("window"), "Rolling std (ddof=1)");

    m.def("ts_max", [](py::array_t<double> input, int window) {
        auto buf = input.request();
        if (buf.ndim != 2) throw std::runtime_error("Input must be 2D");
        idx_t ns = buf.shape[0], nt = buf.shape[1];
        auto result = py::array_t<double>({ns, nt});
        ts_max_inplace(static_cast<double*>(buf.ptr), 
                       static_cast<double*>(result.request().ptr), ns, nt, window);
        return result;
    }, py::arg("input"), py::arg("window"), "Rolling max");

    m.def("ts_min", [](py::array_t<double> input, int window) {
        auto buf = input.request();
        if (buf.ndim != 2) throw std::runtime_error("Input must be 2D");
        idx_t ns = buf.shape[0], nt = buf.shape[1];
        auto result = py::array_t<double>({ns, nt});
        ts_min_inplace(static_cast<double*>(buf.ptr), 
                       static_cast<double*>(result.request().ptr), ns, nt, window);
        return result;
    }, py::arg("input"), py::arg("window"), "Rolling min");
    
    m.def("ts_rank", [](py::array_t<double> input, int window) {
        auto buf = input.request();
        if (buf.ndim != 2) throw std::runtime_error("Input must be 2D");
        idx_t ns = buf.shape[0], nt = buf.shape[1];
        auto result = py::array_t<double>({ns, nt});
        ts_rank_inplace(static_cast<double*>(buf.ptr), 
                        static_cast<double*>(result.request().ptr), ns, nt, window);
        return result;
    }, py::arg("input"), py::arg("window"), "Rolling percentile rank");
    
    m.def("ts_slope", [](py::array_t<double> input, int window) {
        auto buf = input.request();
        if (buf.ndim != 2) throw std::runtime_error("Input must be 2D");
        idx_t ns = buf.shape[0], nt = buf.shape[1];
        auto result = py::array_t<double>({ns, nt});
        ts_slope_inplace(static_cast<double*>(buf.ptr), 
                         static_cast<double*>(result.request().ptr), ns, nt, window);
        return result;
    }, py::arg("input"), py::arg("window"), "Rolling linear regression slope");
    
    m.def("ts_intercept", [](py::array_t<double> input, int window) {
        auto buf = input.request();
        if (buf.ndim != 2) throw std::runtime_error("Input must be 2D");
        idx_t ns = buf.shape[0], nt = buf.shape[1];
        auto result = py::array_t<double>({ns, nt});
        ts_intercept_inplace(static_cast<double*>(buf.ptr), 
                             static_cast<double*>(result.request().ptr), ns, nt, window);
        return result;
    }, py::arg("input"), py::arg("window"), "Rolling linear regression intercept");
    
    m.def("ts_trend_r2", [](py::array_t<double> input, int window) {
        auto buf = input.request();
        if (buf.ndim != 2) throw std::runtime_error("Input must be 2D");
        idx_t ns = buf.shape[0], nt = buf.shape[1];
        auto result = py::array_t<double>({ns, nt});
        ts_trend_r2_inplace(static_cast<double*>(buf.ptr), 
                            static_cast<double*>(result.request().ptr), ns, nt, window);
        return result;
    }, py::arg("input"), py::arg("window"), "Rolling linear regression R-squared");
    
    m.def("ts_decay_linear", [](py::array_t<double> input, int window) {
        auto buf = input.request();
        if (buf.ndim != 2) throw std::runtime_error("Input must be 2D");
        idx_t ns = buf.shape[0], nt = buf.shape[1];
        auto result = py::array_t<double>({ns, nt});
        ts_decay_linear_inplace(static_cast<double*>(buf.ptr), 
                                static_cast<double*>(result.request().ptr), ns, nt, window);
        return result;
    }, py::arg("input"), py::arg("window"), "Linear decay weighted average");
    
    m.def("ts_arg_max", [](py::array_t<double> input, int window) {
        auto buf = input.request();
        if (buf.ndim != 2) throw std::runtime_error("Input must be 2D");
        idx_t ns = buf.shape[0], nt = buf.shape[1];
        auto result = py::array_t<double>({ns, nt});
        ts_arg_max_inplace(static_cast<double*>(buf.ptr), 
                           static_cast<double*>(result.request().ptr), ns, nt, window);
        return result;
    }, py::arg("input"), py::arg("window"), "Rolling argmax position");
    
    m.def("ts_arg_min", [](py::array_t<double> input, int window) {
        auto buf = input.request();
        if (buf.ndim != 2) throw std::runtime_error("Input must be 2D");
        idx_t ns = buf.shape[0], nt = buf.shape[1];
        auto result = py::array_t<double>({ns, nt});
        ts_arg_min_inplace(static_cast<double*>(buf.ptr), 
                           static_cast<double*>(result.request().ptr), ns, nt, window);
        return result;
    }, py::arg("input"), py::arg("window"), "Rolling argmin position");

    m.def("trend", [](py::array_t<double> buy, py::array_t<double> sell) {
        auto bbuf = buy.request();
        auto sbuf = sell.request();
        if (bbuf.ndim != 2 || sbuf.ndim != 2) throw std::runtime_error("Input must be 2D");
        if (bbuf.shape[0] != sbuf.shape[0] || bbuf.shape[1] != sbuf.shape[1]) {
            throw std::runtime_error("Input shapes must match");
        }
        idx_t ns = bbuf.shape[0], nt = bbuf.shape[1];
        auto result = py::array_t<double>({ns, nt});
        trend_inplace(
            static_cast<double*>(bbuf.ptr),
            static_cast<double*>(sbuf.ptr),
            static_cast<double*>(result.request().ptr),
            ns,
            nt
        );
        return result;
    }, py::arg("buy"), py::arg("sell"), "Stateful trend gate");

    m.def("cross_above", [](py::array_t<double> x, py::array_t<double> y) {
        auto xbuf = x.request();
        auto ybuf = y.request();
        if (xbuf.ndim != 2 || ybuf.ndim != 2) throw std::runtime_error("Input must be 2D");
        if (xbuf.shape[0] != ybuf.shape[0] || xbuf.shape[1] != ybuf.shape[1]) {
            throw std::runtime_error("Input shapes must match");
        }
        idx_t ns = xbuf.shape[0], nt = xbuf.shape[1];
        auto result = py::array_t<double>({ns, nt});
        cross_above_inplace(
            static_cast<double*>(xbuf.ptr),
            static_cast<double*>(ybuf.ptr),
            static_cast<double*>(result.request().ptr),
            ns,
            nt
        );
        return result;
    }, py::arg("x"), py::arg("y"), "Cross above trigger");

    m.def("cross_below", [](py::array_t<double> x, py::array_t<double> y) {
        auto xbuf = x.request();
        auto ybuf = y.request();
        if (xbuf.ndim != 2 || ybuf.ndim != 2) throw std::runtime_error("Input must be 2D");
        if (xbuf.shape[0] != ybuf.shape[0] || xbuf.shape[1] != ybuf.shape[1]) {
            throw std::runtime_error("Input shapes must match");
        }
        idx_t ns = xbuf.shape[0], nt = xbuf.shape[1];
        auto result = py::array_t<double>({ns, nt});
        cross_below_inplace(
            static_cast<double*>(xbuf.ptr),
            static_cast<double*>(ybuf.ptr),
            static_cast<double*>(result.request().ptr),
            ns,
            nt
        );
        return result;
    }, py::arg("x"), py::arg("y"), "Cross below trigger");
    
    m.def("cs_rank", [](py::array_t<double> input) {
        auto buf = input.request();
        if (buf.ndim != 2) throw std::runtime_error("Input must be 2D");
        idx_t ns = buf.shape[0], nt = buf.shape[1];
        auto result = py::array_t<double>({ns, nt});
        cs_rank_inplace(static_cast<double*>(buf.ptr), 
                        static_cast<double*>(result.request().ptr), ns, nt);
        return result;
    }, py::arg("input"), "Cross-sectional percentile rank");
    
    m.def("cs_zscore", [](py::array_t<double> input) {
        auto buf = input.request();
        if (buf.ndim != 2) throw std::runtime_error("Input must be 2D");
        idx_t ns = buf.shape[0], nt = buf.shape[1];
        auto result = py::array_t<double>({ns, nt});
        cs_zscore_inplace(static_cast<double*>(buf.ptr), 
                          static_cast<double*>(result.request().ptr), ns, nt);
        return result;
    }, py::arg("input"), "Cross-sectional z-score");
    
    m.def("cs_minmax", [](py::array_t<double> input) {
        auto buf = input.request();
        if (buf.ndim != 2) throw std::runtime_error("Input must be 2D");
        idx_t ns = buf.shape[0], nt = buf.shape[1];
        auto result = py::array_t<double>({ns, nt});
        cs_minmax_inplace(static_cast<double*>(buf.ptr), 
                          static_cast<double*>(result.request().ptr), ns, nt);
        return result;
    }, py::arg("input"), "Cross-sectional min-max normalization");
    
    m.def("ts_delay", [](py::array_t<double> input, int n) {
        auto buf = input.request();
        if (buf.ndim != 2) throw std::runtime_error("Input must be 2D");
        idx_t ns = buf.shape[0], nt = buf.shape[1];
        auto result = py::array_t<double>({ns, nt});
        ts_delay_inplace(static_cast<double*>(buf.ptr), 
                         static_cast<double*>(result.request().ptr), ns, nt, n);
        return result;
    }, py::arg("input"), py::arg("n"), "Time series delay (shift)");
    
    m.def("ts_delta", [](py::array_t<double> input, int n) {
        auto buf = input.request();
        if (buf.ndim != 2) throw std::runtime_error("Input must be 2D");
        idx_t ns = buf.shape[0], nt = buf.shape[1];
        auto result = py::array_t<double>({ns, nt});
        ts_delta_inplace(static_cast<double*>(buf.ptr), 
                         static_cast<double*>(result.request().ptr), ns, nt, n);
        return result;
    }, py::arg("input"), py::arg("n"), "Time series delta (difference)");
    
    m.def("ts_zscore", [](py::array_t<double> input, int window) {
        auto buf = input.request();
        if (buf.ndim != 2) throw std::runtime_error("Input must be 2D");
        idx_t ns = buf.shape[0], nt = buf.shape[1];
        auto result = py::array_t<double>({ns, nt});
        ts_zscore_inplace(static_cast<double*>(buf.ptr), 
                          static_cast<double*>(result.request().ptr), ns, nt, window);
        return result;
    }, py::arg("input"), py::arg("window"), "Rolling z-score");
}

