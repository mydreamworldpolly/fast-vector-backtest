// backtest_engine.cpp (v4 - Final Corrected Version)

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <Eigen/Dense>
#include <vector>
#include <string>
#include <cmath>
#include <limits>
#include <numeric>
#include <algorithm>
#include <cstring>
#include <map>
#include <omp.h>
//#include <iostream> 
namespace py = pybind11;

// Using Eigen types
using Eigen::MatrixXd;
using Eigen::VectorXd;
using Eigen::ArrayXd;
using Eigen::Map;
using Eigen::Ref; // Use Ref for passing Eigen objects between functions

using RowMajorMatrixXd = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;


struct MetricsResult {
    std::string formula;
    double total_return_strategy = std::nan(""), annualized_return_strategy = std::nan(""), max_drawdown_strategy = std::nan(""),
           sharpe_ratio_strategy = std::nan(""), calmar_ratio_strategy = std::nan(""), ulcer_index_strategy = std::nan(""),
           upi_strategy = std::nan(""), alpha = std::nan(""), ir = std::nan(""), relative_winrate = std::nan(""),
           absolute_winrate = std::nan(""), weekly_relative_winrate = std::nan(""), weekly_absolute_winrate = std::nan(""),
           monthly_relative_winrate = std::nan(""), monthly_absolute_winrate = std::nan(""), trade_winrate = std::nan(""),
           avg_profit = std::nan(""), avg_loss = std::nan(""), profit_loss_ratio = std::nan(""), avg_holding_days = std::nan("");
    int trades_count = 0;
};

struct Trade {
    double trade_return;
    int holding_days;
};


struct PnlGenerationResult {
    VectorXd pnl_log;
    RowMajorMatrixXd signal_freq;
    double avg_turnover = 0.0;
    int source_index = -1;
};

MetricsResult calculate_single_formula_metrics(
    const Ref<const VectorXd>& pnl_strategy,
    const Ref<const VectorXd>& pnl_base,
    const Ref<const RowMajorMatrixXd>& signal_freq_strategy,
    const Ref<const RowMajorMatrixXd>& forward_return,
    const std::vector<long>& dates,
    int dataperyear,
    double fee,
    const std::string& formula_str,
    const Eigen::RowVectorXd* initial_prev_signal = nullptr
);

struct SignalMatrixView {
    const void* ptr = nullptr;
    Eigen::Index rows = 0;
    Eigen::Index cols = 0;
    bool is_float16 = false;
    bool is_float32 = false;
};

inline double half_to_double(uint16_t h) {
    const uint16_t sign = static_cast<uint16_t>((h >> 15) & 0x1);
    const uint16_t exp = static_cast<uint16_t>((h >> 10) & 0x1f);
    const uint16_t frac = static_cast<uint16_t>(h & 0x03ff);
    const double sign_val = sign ? -1.0 : 1.0;
    if (exp == 0) {
        if (frac == 0) {
            return sign ? -0.0 : 0.0;
        }
        return sign_val * std::ldexp(static_cast<double>(frac), -24);
    }
    if (exp == 0x1f) {
        return frac == 0 ? sign_val * std::numeric_limits<double>::infinity()
                         : std::numeric_limits<double>::quiet_NaN();
    }
    return sign_val * std::ldexp(1.0 + static_cast<double>(frac) / 1024.0, static_cast<int>(exp) - 15);
}

template <typename T>
inline double score_to_double(T value) {
    return static_cast<double>(value);
}

template <>
inline double score_to_double<uint16_t>(uint16_t value) {
    return half_to_double(value);
}

SignalMatrixView get_signal_matrix_view(const py::array& arr, const char* arg_name) {
    py::buffer_info buf = arr.request();
    if (buf.ndim != 2) {
        throw std::invalid_argument(std::string(arg_name) + " must be a 2D array.");
    }
    if (buf.strides.size() != 2) {
        throw std::invalid_argument(std::string(arg_name) + " strides are invalid.");
    }

    const auto itemsize = static_cast<py::ssize_t>(buf.itemsize);
    const auto expected_row_stride = static_cast<py::ssize_t>(buf.shape[1]) * itemsize;
    if (buf.strides[1] != itemsize || buf.strides[0] != expected_row_stride) {
        throw std::invalid_argument(std::string(arg_name) + " must be C-contiguous.");
    }

    const auto fmt_f32 = py::format_descriptor<float>::format();
    const auto fmt_f64 = py::format_descriptor<double>::format();
    const bool is_f16 = (buf.format == "e" && itemsize == 2);
    if (!is_f16 && buf.format != fmt_f32 && buf.format != fmt_f64) {
        throw std::invalid_argument(std::string(arg_name) + " must have dtype float16, float32 or float64.");
    }

    SignalMatrixView view;
    view.ptr = buf.ptr;
    view.rows = static_cast<Eigen::Index>(buf.shape[0]);
    view.cols = static_cast<Eigen::Index>(buf.shape[1]);
    view.is_float16 = is_f16;
    view.is_float32 = (buf.format == fmt_f32);
    return view;
}

template <typename SignalT>
MetricsResult calculate_single_formula_metrics_from_signal(
    const SignalT* signal_ptr,
    Eigen::Index rows,
    Eigen::Index cols,
    const Ref<const RowMajorMatrixXd>& forward_return_full,
    int T,
    double fee,
    int start_idx,
    int end_idx,
    const Ref<const VectorXd>& pnl_base_window,
    const Ref<const RowMajorMatrixXd>& day_return_window,
    const std::vector<long>& dates,
    int dataperyear,
    const std::string& formula_str
) {
    const Eigen::Index window_len = static_cast<Eigen::Index>(end_idx - start_idx);
    RowMajorMatrixXd signal_freq_window(window_len, cols);
    VectorXd pnl_window(window_len);
    Eigen::RowVectorXd prev_signal = Eigen::RowVectorXd::Zero(cols);
    Eigen::RowVectorXd signal_before_window = Eigen::RowVectorXd::Zero(cols);
    Eigen::RowVectorXd current_signal = Eigen::RowVectorXd::Zero(cols);
    Eigen::Index out_row = 0;

    for (Eigen::Index r = 0; r < std::min<Eigen::Index>(rows, end_idx); ++r) {
        if (r % T == 0) {
            const SignalT* row_ptr = signal_ptr + r * cols;
            double row_sum = 0.0;
            for (Eigen::Index c = 0; c < cols; ++c) {
                row_sum += score_to_double(row_ptr[c]);
            }
            if (std::abs(row_sum) > 1e-9) {
                const double inv_sum = 1.0 / row_sum;
                for (Eigen::Index c = 0; c < cols; ++c) {
                    current_signal(c) = score_to_double(row_ptr[c]) * inv_sum;
                }
            } else {
                current_signal.setZero();
            }
        }

        if (r >= start_idx) {
            if (r == start_idx) {
                signal_before_window = prev_signal;
            }
            signal_freq_window.row(out_row) = current_signal;
            double gross_pnl = 0.0;
            for (Eigen::Index c = 0; c < cols; ++c) {
                gross_pnl += current_signal(c) * forward_return_full(r, c);
            }
            const double turnover =
                (r == 0) ? current_signal.cwiseAbs().sum() : (current_signal - prev_signal).cwiseAbs().sum();
            pnl_window(out_row) = gross_pnl - turnover * fee;
            ++out_row;
        }

        prev_signal = current_signal;
    }

    return calculate_single_formula_metrics(
        pnl_window,
        pnl_base_window,
        signal_freq_window,
        day_return_window,
        dates,
        dataperyear,
        fee,
        formula_str,
        &signal_before_window
    );
}

py::array_t<double> vector_to_numpy(const VectorXd& vec) {
    py::array_t<double> out(vec.size());
    std::memcpy(out.mutable_data(), vec.data(), sizeof(double) * static_cast<size_t>(vec.size()));
    return out;
}

py::array_t<double> matrix_to_numpy(const RowMajorMatrixXd& mat) {
    py::array_t<double> out({mat.rows(), mat.cols()});
    std::memcpy(out.mutable_data(), mat.data(), sizeof(double) * static_cast<size_t>(mat.size()));
    return out;
}

template <typename ScoreT>
void build_masked_top_n_signal_single(
    const ScoreT* score_ptr,
    const bool* mask_ptr,
    Eigen::Index rows,
    Eigen::Index cols,
    int n,
    float* out_ptr
) {
    std::vector<double> valid_vals;
    valid_vals.reserve(static_cast<size_t>(cols));

    for (Eigen::Index r = 0; r < rows; ++r) {
        const ScoreT* score_row = score_ptr + r * cols;
        float* out_row = out_ptr + r * cols;
        std::fill(out_row, out_row + cols, 0.0f);
        valid_vals.clear();

        for (Eigen::Index c = 0; c < cols; ++c) {
            const double v = score_to_double(score_row[c]);
            const bool valid = std::isfinite(v) && (mask_ptr == nullptr || mask_ptr[r * cols + c]);
            if (valid) {
                valid_vals.push_back(v);
            }
        }

        if (valid_vals.empty()) {
            continue;
        }
        if (n >= static_cast<int>(valid_vals.size())) {
            for (Eigen::Index c = 0; c < cols; ++c) {
                const double v = score_to_double(score_row[c]);
                const bool valid = std::isfinite(v) && (mask_ptr == nullptr || mask_ptr[r * cols + c]);
                if (valid) {
                    out_row[c] = 1.0f;
                }
            }
            continue;
        }

        const auto kth = valid_vals.begin() + (valid_vals.size() - static_cast<size_t>(n));
        std::nth_element(valid_vals.begin(), kth, valid_vals.end());
        const double threshold = *kth;

        for (Eigen::Index c = 0; c < cols; ++c) {
            const double v = score_to_double(score_row[c]);
                const bool valid = std::isfinite(v) && (mask_ptr == nullptr || mask_ptr[r * cols + c]);
            if (valid && v >= threshold) {
                out_row[c] = 1.0f;
            }
        }
    }
}

template <typename ScoreT>
void build_masked_threshold_signal_single(
    const ScoreT* score_ptr,
    const bool* mask_ptr,
    Eigen::Index rows,
    Eigen::Index cols,
    double threshold,
    bool greater_than,
    float* out_ptr
) {
    for (Eigen::Index r = 0; r < rows; ++r) {
        const ScoreT* score_row = score_ptr + r * cols;
        float* out_row = out_ptr + r * cols;
        for (Eigen::Index c = 0; c < cols; ++c) {
            const double v = score_to_double(score_row[c]);
            const bool valid = std::isfinite(v) && (mask_ptr == nullptr || mask_ptr[r * cols + c]);
            const bool chosen = greater_than ? (v > threshold) : (v < threshold);
            out_row[c] = (valid && chosen) ? 1.0f : 0.0f;
        }
    }
}

template <typename ScoreT>
void set_top_n_weights_from_score_row(
    const ScoreT* score_row,
    const bool* mask_row,
    Eigen::Index cols,
    int n,
    Eigen::RowVectorXd& current_signal,
    std::vector<double>& valid_vals
) {
    current_signal.setZero();
    valid_vals.clear();

    for (Eigen::Index c = 0; c < cols; ++c) {
        const double v = score_to_double(score_row[c]);
        const bool valid = std::isfinite(v) && (mask_row == nullptr || mask_row[c]);
        if (valid) {
            valid_vals.push_back(v);
        }
    }
    if (valid_vals.empty()) {
        return;
    }

    Eigen::Index selected = 0;
    if (n >= static_cast<int>(valid_vals.size())) {
        for (Eigen::Index c = 0; c < cols; ++c) {
            const double v = score_to_double(score_row[c]);
            const bool valid = std::isfinite(v) && (mask_row == nullptr || mask_row[c]);
            if (valid) {
                current_signal(c) = 1.0;
                ++selected;
            }
        }
    } else {
        const auto kth = valid_vals.begin() + (valid_vals.size() - static_cast<size_t>(n));
        std::nth_element(valid_vals.begin(), kth, valid_vals.end());
        const double threshold = *kth;
        for (Eigen::Index c = 0; c < cols; ++c) {
            const double v = score_to_double(score_row[c]);
            const bool valid = std::isfinite(v) && (mask_row == nullptr || mask_row[c]);
            if (valid && v >= threshold) {
                current_signal(c) = 1.0;
                ++selected;
            }
        }
    }

    if (selected > 0) {
        current_signal /= static_cast<double>(selected);
    } else {
        current_signal.setZero();
    }
}

template <typename ScoreT>
void set_threshold_weights_from_score_row(
    const ScoreT* score_row,
    const bool* mask_row,
    Eigen::Index cols,
    double threshold,
    bool greater_than,
    Eigen::RowVectorXd& current_signal
) {
    current_signal.setZero();
    Eigen::Index selected = 0;
    for (Eigen::Index c = 0; c < cols; ++c) {
        const double v = score_to_double(score_row[c]);
        const bool valid = std::isfinite(v) && (mask_row == nullptr || mask_row[c]);
        const bool chosen = greater_than ? (v > threshold) : (v < threshold);
        if (valid && chosen) {
            current_signal(c) = 1.0;
            ++selected;
        }
    }
    if (selected > 0) {
        current_signal /= static_cast<double>(selected);
    }
}

template <typename ScoreT>
MetricsResult calculate_single_formula_metrics_from_top_n_score(
    const ScoreT* score_ptr,
    const bool* mask_ptr,
    Eigen::Index rows,
    Eigen::Index cols,
    int n,
    const Ref<const RowMajorMatrixXd>& forward_return_full,
    int T,
    double fee,
    int start_idx,
    int end_idx,
    const Ref<const VectorXd>& pnl_base_window,
    const Ref<const RowMajorMatrixXd>& day_return_window,
    const std::vector<long>& dates,
    int dataperyear,
    const std::string& formula_str
) {
    const Eigen::Index window_len = static_cast<Eigen::Index>(end_idx - start_idx);
    RowMajorMatrixXd signal_freq_window(window_len, cols);
    VectorXd pnl_window(window_len);
    Eigen::RowVectorXd prev_signal = Eigen::RowVectorXd::Zero(cols);
    Eigen::RowVectorXd signal_before_window = Eigen::RowVectorXd::Zero(cols);
    Eigen::RowVectorXd current_signal = Eigen::RowVectorXd::Zero(cols);
    std::vector<double> valid_vals;
    valid_vals.reserve(static_cast<size_t>(cols));
    Eigen::Index out_row = 0;

    for (Eigen::Index r = 0; r < std::min<Eigen::Index>(rows, end_idx); ++r) {
        if (r % T == 0) {
            set_top_n_weights_from_score_row(
                score_ptr + r * cols,
                mask_ptr == nullptr ? nullptr : mask_ptr + r * cols,
                cols,
                n,
                current_signal,
                valid_vals
            );
        }
        if (mask_ptr != nullptr) {
            const bool* mask_row = mask_ptr + r * cols;
            for (Eigen::Index c = 0; c < cols; ++c) {
                if (!mask_row[c]) {
                    current_signal(c) = 0.0;
                }
            }
        }

        if (r >= start_idx) {
            if (r == start_idx) {
                signal_before_window = prev_signal;
            }
            signal_freq_window.row(out_row) = current_signal;
            double gross_pnl = 0.0;
            for (Eigen::Index c = 0; c < cols; ++c) {
                gross_pnl += current_signal(c) * forward_return_full(r, c);
            }
            const double turnover =
                (r == 0) ? current_signal.cwiseAbs().sum() : (current_signal - prev_signal).cwiseAbs().sum();
            pnl_window(out_row) = gross_pnl - turnover * fee;
            ++out_row;
        }

        prev_signal = current_signal;
    }

    return calculate_single_formula_metrics(
        pnl_window,
        pnl_base_window,
        signal_freq_window,
        day_return_window,
        dates,
        dataperyear,
        fee,
        formula_str,
        &signal_before_window
    );
}

template <typename ScoreT>
MetricsResult calculate_single_formula_metrics_from_threshold_score(
    const ScoreT* score_ptr,
    const bool* mask_ptr,
    Eigen::Index rows,
    Eigen::Index cols,
    double threshold,
    bool greater_than,
    const Ref<const RowMajorMatrixXd>& forward_return_full,
    int T,
    double fee,
    int start_idx,
    int end_idx,
    const Ref<const VectorXd>& pnl_base_window,
    const Ref<const RowMajorMatrixXd>& day_return_window,
    const std::vector<long>& dates,
    int dataperyear,
    const std::string& formula_str
) {
    const Eigen::Index window_len = static_cast<Eigen::Index>(end_idx - start_idx);
    RowMajorMatrixXd signal_freq_window(window_len, cols);
    VectorXd pnl_window(window_len);
    Eigen::RowVectorXd prev_signal = Eigen::RowVectorXd::Zero(cols);
    Eigen::RowVectorXd signal_before_window = Eigen::RowVectorXd::Zero(cols);
    Eigen::RowVectorXd current_signal = Eigen::RowVectorXd::Zero(cols);
    Eigen::Index out_row = 0;

    for (Eigen::Index r = 0; r < std::min<Eigen::Index>(rows, end_idx); ++r) {
        if (r % T == 0) {
            set_threshold_weights_from_score_row(
                score_ptr + r * cols,
                mask_ptr == nullptr ? nullptr : mask_ptr + r * cols,
                cols,
                threshold,
                greater_than,
                current_signal
            );
        }
        if (mask_ptr != nullptr) {
            const bool* mask_row = mask_ptr + r * cols;
            for (Eigen::Index c = 0; c < cols; ++c) {
                if (!mask_row[c]) {
                    current_signal(c) = 0.0;
                }
            }
        }

        if (r >= start_idx) {
            if (r == start_idx) {
                signal_before_window = prev_signal;
            }
            signal_freq_window.row(out_row) = current_signal;
            double gross_pnl = 0.0;
            for (Eigen::Index c = 0; c < cols; ++c) {
                gross_pnl += current_signal(c) * forward_return_full(r, c);
            }
            const double turnover =
                (r == 0) ? current_signal.cwiseAbs().sum() : (current_signal - prev_signal).cwiseAbs().sum();
            pnl_window(out_row) = gross_pnl - turnover * fee;
            ++out_row;
        }

        prev_signal = current_signal;
    }

    return calculate_single_formula_metrics(
        pnl_window,
        pnl_base_window,
        signal_freq_window,
        day_return_window,
        dates,
        dataperyear,
        fee,
        formula_str,
        &signal_before_window
    );
}



double annualized_return_from_log_mean(double mean_log_return, int dataperyear) {
    return std::exp(mean_log_return * static_cast<double>(dataperyear)) - 1.0;
}

std::vector<Trade> get_trades_for_asset(
    const Ref<const VectorXd>& signal,
    const Ref<const VectorXd>& returns,
    double fee,
    double initial_prev_weight = 0.0
) {
    if (signal.size() != returns.size()) {
        throw std::invalid_argument("Signal and returns vectors must have the same size.");
    }

    std::vector<Trade> trades;
    int n = signal.size();
    //Eigen::VectorXd temp1 = signal;
    //Eigen::VectorXd temp2 = returns;

    for (int i = 0; i < n; ++i) {
        if (signal(i) != 0) {

            int start_index = i;
            int end_index = start_index;

            while (end_index + 1 < n && signal(end_index + 1) != 0) {
                end_index++;
            }

            double cumulative_log_return = 0.0;
            double prev_weight = (start_index > 0) ? signal(start_index - 1) : initial_prev_weight;
            for (int k = start_index; k <= end_index; ++k) {
                const double current_weight = signal(k);
                cumulative_log_return += returns(k) * current_weight;
                cumulative_log_return -= std::abs(current_weight - prev_weight) * fee;
                prev_weight = current_weight;
            }
            if (end_index + 1 < n) {
                cumulative_log_return -= std::abs(signal(end_index + 1) - prev_weight) * fee;
            }

            trades.push_back({
                std::exp(cumulative_log_return) - 1.0,
                end_index - start_index + 1
                });

            i = end_index;
        }
    }
    return trades;
}

MetricsResult calculate_single_formula_metrics(const Ref<const VectorXd>& pnl_strategy, const Ref<const VectorXd>& pnl_base, const Ref<const RowMajorMatrixXd>& signal_freq_strategy, const Ref<const RowMajorMatrixXd>& forward_return, const std::vector<long>& dates, int dataperyear, double fee, const std::string& formula_str, const Eigen::RowVectorXd* initial_prev_signal) {
    
    if (pnl_strategy.size() != pnl_base.size() ||
        signal_freq_strategy.rows() != forward_return.rows() ||
        dates.size() != pnl_strategy.size()) {
        throw std::invalid_argument("Input dimensions mismatch");
    }
    
    
    double rf = 0.02;

    MetricsResult res;
    res.formula = formula_str;
    if (pnl_strategy.size() == 0) { return res; }
    std::vector<Trade> all_trades;
    for (int j = 0; j < signal_freq_strategy.cols(); ++j) {
        double initial_prev_weight = initial_prev_signal == nullptr ? 0.0 : (*initial_prev_signal)(j);
        auto asset_trades = get_trades_for_asset(signal_freq_strategy.col(j), forward_return.col(j), fee, initial_prev_weight);
        all_trades.insert(all_trades.end(), asset_trades.begin(), asset_trades.end());
    }
    if (!all_trades.empty()) {
        double win_count = 0, total_profit = 0, total_loss = 0, total_holding_days = 0;
        int profit_trades_count = 0, loss_trades_count = 0;
        for (const auto& trade : all_trades) {
            if (trade.trade_return > 0) { win_count++; total_profit += trade.trade_return; profit_trades_count++; }
            else if (trade.trade_return < 0) { total_loss += trade.trade_return; loss_trades_count++; }
            total_holding_days += trade.holding_days;
        }
        res.trades_count = all_trades.size();
        if (res.trades_count > 0) {
            res.trade_winrate = win_count / res.trades_count;
            res.avg_holding_days = total_holding_days / res.trades_count;
        }
        res.avg_profit = profit_trades_count > 0 ? total_profit / profit_trades_count : 0.0;
        res.avg_loss = loss_trades_count > 0 ? total_loss / loss_trades_count : 0.0;
        res.profit_loss_ratio = (res.avg_loss == 0) ? std::numeric_limits<double>::infinity() : std::abs(res.avg_profit / res.avg_loss);
    }
    ArrayXd pnl_s = pnl_strategy; ArrayXd pnl_b = pnl_base; long n_days = pnl_s.size();
    if (n_days == 0) return res;

    const double daily_rf_log = std::log1p(rf) / static_cast<double>(dataperyear);
    double total_log_return = pnl_s.sum();
    res.total_return_strategy = std::exp(total_log_return) - 1.0;
    res.annualized_return_strategy = annualized_return_from_log_mean(pnl_s.mean(), dataperyear);

    ArrayXd cum_log_returns = pnl_s;
    for (long i = 1; i < n_days; ++i) {
        cum_log_returns(i) += cum_log_returns(i - 1);
    }
    ArrayXd equity_curve = cum_log_returns.exp();

    ArrayXd high_water_mark(n_days);
    high_water_mark(0) = std::max(1.0, equity_curve(0));
    for (long i = 1; i < n_days; ++i) { high_water_mark(i) = std::max(high_water_mark(i - 1), equity_curve(i)); }

    ArrayXd drawdown = equity_curve / high_water_mark - 1.0;
    res.max_drawdown_strategy = drawdown.minCoeff();

    res.ulcer_index_strategy = std::sqrt((drawdown.square()).mean());

    double std_dev = (n_days > 1) ? std::sqrt((pnl_s - pnl_s.mean()).square().sum() / (n_days - 1)) : 0.0;
    double annualized_std_dev = std_dev * std::sqrt((double)dataperyear);
    res.sharpe_ratio_strategy = (annualized_std_dev == 0) ? 0.0 : ((pnl_s.mean() - daily_rf_log) / std_dev) * std::sqrt((double)dataperyear);

    const double EPSILON = 1e-10;
    res.calmar_ratio_strategy = (std::abs(res.max_drawdown_strategy) < EPSILON) ? 
    std::numeric_limits<double>::infinity() : 
    res.annualized_return_strategy / std::abs(res.max_drawdown_strategy);

    res.upi_strategy = (res.ulcer_index_strategy == 0) ? std::numeric_limits<double>::infinity() : res.annualized_return_strategy / res.ulcer_index_strategy;

    ArrayXd alphadf = pnl_s - pnl_b;
    double alpha_std_dev = (n_days > 1) ? std::sqrt((alphadf - alphadf.mean()).square().sum() / (n_days - 1)) : 0.0;
    res.alpha = annualized_return_from_log_mean(alphadf.mean(), dataperyear); res.ir = (alpha_std_dev == 0) ? 0.0 : (alphadf.mean() / alpha_std_dev) * std::sqrt((double)dataperyear);

    res.absolute_winrate = (double)(pnl_s > 0).count() / n_days; res.relative_winrate = (double)(alphadf > 0).count() / n_days;
    std::map<int, double> weekly_pnl_s, weekly_alpha, monthly_pnl_s, monthly_alpha;
    for (long i = 0; i < n_days; ++i) {
        time_t d = dates[i];
        #ifdef _MSC_VER
        tm timeinfo; gmtime_s(&timeinfo, &d);
        int week_num = timeinfo.tm_year * 52 + timeinfo.tm_yday / 7;
        int month_num = timeinfo.tm_year * 12 + timeinfo.tm_mon;
        #else
        tm timeinfo{};
        #if defined(__unix__) || defined(__APPLE__)
        gmtime_r(&d, &timeinfo);
        #else
        if (tm* ti = std::gmtime(&d)) { timeinfo = *ti; }
        #endif
        int week_num = timeinfo.tm_year * 52 + timeinfo.tm_yday / 7;
        int month_num = timeinfo.tm_year * 12 + timeinfo.tm_mon;
        #endif
        weekly_pnl_s[week_num] += pnl_s[i]; weekly_alpha[week_num] += alphadf[i];
        monthly_pnl_s[month_num] += pnl_s[i]; monthly_alpha[month_num] += alphadf[i];
    }
    auto calculate_winrate = [](const std::map<int, double>& summed_pnl) { if (summed_pnl.empty()) return 0.0; double wins = 0; for (const auto& pair : summed_pnl) { if (pair.second > 0) wins++; } return wins / summed_pnl.size(); };
    res.weekly_absolute_winrate = calculate_winrate(weekly_pnl_s); res.weekly_relative_winrate = calculate_winrate(weekly_alpha);
    res.monthly_absolute_winrate = calculate_winrate(monthly_pnl_s); res.monthly_relative_winrate = calculate_winrate(monthly_alpha);
    return res;
}

std::vector<MetricsResult> run_walk_forward_chunk(
    const std::vector<std::string>& candidate_formulas,
    const std::vector<py::array_t<double>>& pnl_window_list,
    const std::vector<py::array_t<double>>& signal_freq_window_list,
    py::array_t<double> pnl_base_window_arr,
    py::array_t<double> day_return_train_arr,
    const std::vector<long>& dates,
    int dataperyear,
    double fee
) {


    py::buffer_info pnl_base_buf = pnl_base_window_arr.request();
    Eigen::Map<const RowMajorMatrixXd> pnl_base_window(static_cast<const double*>(pnl_base_buf.ptr), pnl_base_buf.shape[0], pnl_base_buf.shape[1]);

    py::buffer_info day_return_buf = day_return_train_arr.request();
    Eigen::Map<const RowMajorMatrixXd> day_return_train(static_cast<const double*>(day_return_buf.ptr), day_return_buf.shape[0], day_return_buf.shape[1]);




    int num_formulas = candidate_formulas.size();
    std::vector<MetricsResult> all_results(num_formulas);

    py::gil_scoped_release release_gil;

#pragma omp parallel for
    for (int i = 0; i < num_formulas; ++i) {

        const double* pnl_ptr = nullptr;
        const double* signal_ptr = nullptr;
        Eigen::Index pnl_rows = 0, pnl_cols = 0, sig_rows = 0, sig_cols = 0;

        {
            py::gil_scoped_acquire acquire_gil;

            py::buffer_info pnl_buf = pnl_window_list[i].request();
            py::buffer_info sig_buf = signal_freq_window_list[i].request();

            pnl_ptr = static_cast<const double*>(pnl_buf.ptr);
            pnl_rows = pnl_buf.shape[0];
            pnl_cols = pnl_buf.shape[1];
            signal_ptr = static_cast<const double*>(sig_buf.ptr);
            sig_rows = sig_buf.shape[0];
            sig_cols = sig_buf.shape[1];

        }
        Map<const RowMajorMatrixXd> pnl_map(pnl_ptr, pnl_rows, pnl_cols);
        Map<const RowMajorMatrixXd> signal_map(signal_ptr, sig_rows, sig_cols);

        MetricsResult single_result = calculate_single_formula_metrics(
            pnl_map.col(0),
            pnl_base_window.col(0),
            signal_map,
            day_return_train,
            dates,
            dataperyear,
            fee,
            candidate_formulas[i]
        );

        all_results[i] = single_result;
    }

    return all_results;
}



/**
 *
 *
 */
std::vector<PnlGenerationResult> run_signal_to_pnl(
    const std::vector<py::array_t<double>>& signal_list,
    py::array_t<double> forward_return_arr,
    int T,
    double fee
) {
    py::buffer_info fwd_ret_buf = forward_return_arr.request();
    if (fwd_ret_buf.ndim != 2) {
        throw std::invalid_argument("forward_return must be a 2D array.");
    }
    Map<const RowMajorMatrixXd> forward_return(static_cast<const double*>(fwd_ret_buf.ptr), fwd_ret_buf.shape[0], fwd_ret_buf.shape[1]);
    int num_signals = signal_list.size();

    for (int i = 0; i < num_signals; ++i) {
        py::buffer_info sig_buf = signal_list[i].request(false);
        if (sig_buf.ndim != 2 ||
            static_cast<Eigen::Index>(sig_buf.shape[0]) != forward_return.rows() ||
            static_cast<Eigen::Index>(sig_buf.shape[1]) != forward_return.cols()) {
            throw std::invalid_argument("All signals must be 2D arrays with the same dimensions as forward_return.");
        }
    }

    std::vector<PnlGenerationResult> all_results(num_signals);

    py::gil_scoped_release release_gil;

#pragma omp parallel for schedule(static)
    for (int i = 0; i < num_signals; ++i) {
        const double* signal_ptr = nullptr;
        Eigen::Index rows = 0, cols = 0;
        {
            py::gil_scoped_acquire acquire_gil;
            py::buffer_info sig_buf = signal_list[i].request();
            signal_ptr = static_cast<const double*>(sig_buf.ptr);
            rows = sig_buf.shape[0];
            cols = sig_buf.shape[1];
        }

        Map<const RowMajorMatrixXd> signal_raw(signal_ptr, rows, cols);

        RowMajorMatrixXd signal_nom(rows, cols);
        signal_nom.setZero();
        VectorXd row_sums = signal_raw.rowwise().sum();
        for (long r = 0; r < rows; ++r) {
            double denom = row_sums(r);
            if (std::abs(denom) > 1e-9) {
                signal_nom.row(r) = signal_raw.row(r) / denom;
            }
        }

        RowMajorMatrixXd signal_freq(rows, cols);
        Eigen::RowVectorXd last_signal_row = Eigen::RowVectorXd::Zero(cols);
        for (long r = 0; r < rows; ++r) {
            if (r % T == 0) {
                last_signal_row = signal_nom.row(r);
            }
            signal_freq.row(r) = last_signal_row;
        }

        //RowMajorMatrixXd ordinary_returns = (forward_return.array().exp() - 1.0).matrix();
        //VectorXd gross_pnl = (signal_freq.array() * ordinary_returns.array()).rowwise().sum();
        VectorXd gross_pnl = (signal_freq.array() * forward_return.array()).rowwise().sum();

        VectorXd turnover(rows);
        turnover(0) = signal_freq.row(0).cwiseAbs().sum();
        for (long r = 1; r < rows; ++r) {
            turnover(r) = (signal_freq.row(r) - signal_freq.row(r - 1)).cwiseAbs().sum();
        }
        VectorXd cost = turnover * fee;

        //VectorXd net_pnl_arithmetic = gross_pnl - cost;
        //VectorXd pnl_log = (1.0 + net_pnl_arithmetic.array()).log();
        VectorXd pnl_log = gross_pnl - cost;

        all_results[i].pnl_log = pnl_log;
        all_results[i].signal_freq = signal_freq;
        all_results[i].avg_turnover = turnover.mean();
        all_results[i].source_index = i;
    }

    return all_results;
}

std::vector<py::array_t<float>> run_build_masked_top_n_signals(
    const std::vector<py::array>& score_list,
    py::object trade_filter_obj,
    int n
) {
    const int num_scores = static_cast<int>(score_list.size());
    std::vector<SignalMatrixView> score_views;
    score_views.reserve(num_scores);
    for (int i = 0; i < num_scores; ++i) {
        score_views.push_back(get_signal_matrix_view(score_list[i], "score_list"));
    }

    SignalMatrixView mask_view;
    const bool* mask_ptr = nullptr;
    if (!trade_filter_obj.is_none()) {
        py::array mask_arr = trade_filter_obj.cast<py::array>();
        py::buffer_info mask_buf = mask_arr.request();
        if (mask_buf.ndim != 2) {
            throw std::invalid_argument("trade_filter must be a 2D array.");
        }
        const auto itemsize = static_cast<py::ssize_t>(mask_buf.itemsize);
        const auto expected_row_stride = static_cast<py::ssize_t>(mask_buf.shape[1]) * itemsize;
        if (mask_buf.strides[1] != itemsize || mask_buf.strides[0] != expected_row_stride) {
            throw std::invalid_argument("trade_filter must be C-contiguous.");
        }
        const auto fmt_bool = py::format_descriptor<bool>::format();
        if (mask_buf.format != fmt_bool) {
            throw std::invalid_argument("trade_filter must have dtype bool.");
        }
        mask_view.ptr = mask_buf.ptr;
        mask_view.rows = static_cast<Eigen::Index>(mask_buf.shape[0]);
        mask_view.cols = static_cast<Eigen::Index>(mask_buf.shape[1]);
        mask_ptr = static_cast<const bool*>(mask_view.ptr);
    }

    std::vector<py::array_t<float>> outputs;
    outputs.reserve(num_scores);
    if (num_scores == 0) {
        return outputs;
    }

    const auto rows = score_views[0].rows;
    const auto cols = score_views[0].cols;
    if (mask_ptr != nullptr && (mask_view.rows != rows || mask_view.cols != cols)) {
        throw std::invalid_argument("trade_filter shape mismatch.");
    }
    for (const auto& view : score_views) {
        if (view.rows != rows || view.cols != cols) {
            throw std::invalid_argument("score_list shape mismatch.");
        }
        outputs.emplace_back(py::array_t<float>({rows, cols}));
    }

    py::gil_scoped_release release_gil;
#pragma omp parallel for schedule(static)
    for (int i = 0; i < num_scores; ++i) {
        float* out_ptr = outputs[i].mutable_data();
        const auto& view = score_views[i];
        if (view.is_float16) {
            build_masked_top_n_signal_single(
                static_cast<const uint16_t*>(view.ptr),
                mask_ptr,
                rows,
                cols,
                n,
                out_ptr
            );
        } else if (view.is_float32) {
            build_masked_top_n_signal_single(
                static_cast<const float*>(view.ptr),
                mask_ptr,
                rows,
                cols,
                n,
                out_ptr
            );
        } else {
            build_masked_top_n_signal_single(
                static_cast<const double*>(view.ptr),
                mask_ptr,
                rows,
                cols,
                n,
                out_ptr
            );
        }
    }
    return outputs;
}

std::vector<py::array_t<float>> run_build_masked_threshold_signals(
    const std::vector<py::array>& score_list,
    py::object trade_filter_obj,
    double threshold,
    bool greater_than
) {
    const int num_scores = static_cast<int>(score_list.size());
    std::vector<SignalMatrixView> score_views;
    score_views.reserve(num_scores);
    for (int i = 0; i < num_scores; ++i) {
        score_views.push_back(get_signal_matrix_view(score_list[i], "score_list"));
    }

    SignalMatrixView mask_view;
    const bool* mask_ptr = nullptr;
    if (!trade_filter_obj.is_none()) {
        py::array mask_arr = trade_filter_obj.cast<py::array>();
        py::buffer_info mask_buf = mask_arr.request();
        if (mask_buf.ndim != 2) {
            throw std::invalid_argument("trade_filter must be a 2D array.");
        }
        const auto itemsize = static_cast<py::ssize_t>(mask_buf.itemsize);
        const auto expected_row_stride = static_cast<py::ssize_t>(mask_buf.shape[1]) * itemsize;
        if (mask_buf.strides[1] != itemsize || mask_buf.strides[0] != expected_row_stride) {
            throw std::invalid_argument("trade_filter must be C-contiguous.");
        }
        const auto fmt_bool = py::format_descriptor<bool>::format();
        if (mask_buf.format != fmt_bool) {
            throw std::invalid_argument("trade_filter must have dtype bool.");
        }
        mask_view.ptr = mask_buf.ptr;
        mask_view.rows = static_cast<Eigen::Index>(mask_buf.shape[0]);
        mask_view.cols = static_cast<Eigen::Index>(mask_buf.shape[1]);
        mask_ptr = static_cast<const bool*>(mask_view.ptr);
    }

    std::vector<py::array_t<float>> outputs;
    outputs.reserve(num_scores);
    if (num_scores == 0) {
        return outputs;
    }

    const auto rows = score_views[0].rows;
    const auto cols = score_views[0].cols;
    if (mask_ptr != nullptr && (mask_view.rows != rows || mask_view.cols != cols)) {
        throw std::invalid_argument("trade_filter shape mismatch.");
    }
    for (const auto& view : score_views) {
        if (view.rows != rows || view.cols != cols) {
            throw std::invalid_argument("score_list shape mismatch.");
        }
        outputs.emplace_back(py::array_t<float>({rows, cols}));
    }

    py::gil_scoped_release release_gil;
#pragma omp parallel for schedule(static)
    for (int i = 0; i < num_scores; ++i) {
        float* out_ptr = outputs[i].mutable_data();
        const auto& view = score_views[i];
        if (view.is_float16) {
            build_masked_threshold_signal_single(
                static_cast<const uint16_t*>(view.ptr),
                mask_ptr,
                rows,
                cols,
                threshold,
                greater_than,
                out_ptr
            );
        } else if (view.is_float32) {
            build_masked_threshold_signal_single(
                static_cast<const float*>(view.ptr),
                mask_ptr,
                rows,
                cols,
                threshold,
                greater_than,
                out_ptr
            );
        } else {
            build_masked_threshold_signal_single(
                static_cast<const double*>(view.ptr),
                mask_ptr,
                rows,
                cols,
                threshold,
                greater_than,
                out_ptr
            );
        }
    }
    return outputs;
}

std::vector<MetricsResult> run_signal_to_metrics(
    const std::vector<std::string>& candidate_formulas,
    const std::vector<py::array>& signal_list,
    py::array_t<double> forward_return_arr,
    int T,
    double fee,
    int start_idx,
    int end_idx,
    py::array_t<double> pnl_base_window_arr,
    py::array_t<double> day_return_window_arr,
    const std::vector<long>& dates,
    int dataperyear
) {
    py::buffer_info fwd_ret_buf = forward_return_arr.request();
    if (fwd_ret_buf.ndim != 2) {
        throw std::invalid_argument("forward_return must be a 2D array.");
    }
    Map<const RowMajorMatrixXd> forward_return(
        static_cast<const double*>(fwd_ret_buf.ptr),
        fwd_ret_buf.shape[0],
        fwd_ret_buf.shape[1]
    );

    py::buffer_info pnl_base_buf = pnl_base_window_arr.request();
    if (pnl_base_buf.ndim != 2 || pnl_base_buf.shape[1] != 1) {
        throw std::invalid_argument("pnl_base_window must be a 2D column vector.");
    }
    Map<const VectorXd> pnl_base_window(
        static_cast<const double*>(pnl_base_buf.ptr),
        pnl_base_buf.shape[0]
    );

    py::buffer_info day_return_buf = day_return_window_arr.request();
    if (day_return_buf.ndim != 2) {
        throw std::invalid_argument("day_return_window must be a 2D array.");
    }
    Map<const RowMajorMatrixXd> day_return_window(
        static_cast<const double*>(day_return_buf.ptr),
        day_return_buf.shape[0],
        day_return_buf.shape[1]
    );

    const int num_signals = static_cast<int>(signal_list.size());
    if (static_cast<int>(candidate_formulas.size()) != num_signals) {
        throw std::invalid_argument("candidate_formulas and signal_list size mismatch.");
    }
    if (start_idx < 0 || end_idx <= start_idx || end_idx > forward_return.rows()) {
        throw std::invalid_argument("invalid window indices.");
    }
    if (day_return_window.rows() != (end_idx - start_idx) || day_return_window.cols() != forward_return.cols()) {
        throw std::invalid_argument("day_return_window shape mismatch.");
    }
    if (pnl_base_window.size() != (end_idx - start_idx)) {
        throw std::invalid_argument("pnl_base_window length mismatch.");
    }
    if (static_cast<int>(dates.size()) != (end_idx - start_idx)) {
        throw std::invalid_argument("dates length mismatch.");
    }

    std::vector<SignalMatrixView> signal_views;
    signal_views.reserve(num_signals);
    for (int i = 0; i < num_signals; ++i) {
        auto view = get_signal_matrix_view(signal_list[i], "signal_list");
        if (view.rows != forward_return.rows() || view.cols != forward_return.cols()) {
            throw std::invalid_argument("All signals must match forward_return shape.");
        }
        signal_views.push_back(view);
    }

    std::vector<MetricsResult> all_results(num_signals);
    py::gil_scoped_release release_gil;

#pragma omp parallel for schedule(static)
    for (int i = 0; i < num_signals; ++i) {
        const auto& view = signal_views[i];
        if (view.is_float16) {
            all_results[i] = calculate_single_formula_metrics_from_signal(
                static_cast<const uint16_t*>(view.ptr),
                view.rows,
                view.cols,
                forward_return,
                T,
                fee,
                start_idx,
                end_idx,
                pnl_base_window,
                day_return_window,
                dates,
                dataperyear,
                candidate_formulas[i]
            );
        } else if (view.is_float32) {
            all_results[i] = calculate_single_formula_metrics_from_signal(
                static_cast<const float*>(view.ptr),
                view.rows,
                view.cols,
                forward_return,
                T,
                fee,
                start_idx,
                end_idx,
                pnl_base_window,
                day_return_window,
                dates,
                dataperyear,
                candidate_formulas[i]
            );
        } else {
            all_results[i] = calculate_single_formula_metrics_from_signal(
                static_cast<const double*>(view.ptr),
                view.rows,
                view.cols,
                forward_return,
                T,
                fee,
                start_idx,
                end_idx,
                pnl_base_window,
                day_return_window,
                dates,
                dataperyear,
                candidate_formulas[i]
            );
        }
    }

    return all_results;
}

std::vector<MetricsResult> run_scores_to_metrics_top_n(
    const std::vector<std::string>& candidate_formulas,
    const std::vector<py::array>& score_list,
    py::object trade_filter_obj,
    int n,
    py::array_t<double> forward_return_arr,
    int T,
    double fee,
    int start_idx,
    int end_idx,
    py::array_t<double> pnl_base_window_arr,
    py::array_t<double> day_return_window_arr,
    const std::vector<long>& dates,
    int dataperyear
) {
    if (n <= 0) {
        throw std::invalid_argument("n must be positive.");
    }
    py::buffer_info fwd_ret_buf = forward_return_arr.request();
    if (fwd_ret_buf.ndim != 2) {
        throw std::invalid_argument("forward_return must be a 2D array.");
    }
    Map<const RowMajorMatrixXd> forward_return(
        static_cast<const double*>(fwd_ret_buf.ptr),
        fwd_ret_buf.shape[0],
        fwd_ret_buf.shape[1]
    );

    py::buffer_info pnl_base_buf = pnl_base_window_arr.request();
    if (pnl_base_buf.ndim != 2 || pnl_base_buf.shape[1] != 1) {
        throw std::invalid_argument("pnl_base_window must be a 2D column vector.");
    }
    Map<const VectorXd> pnl_base_window(
        static_cast<const double*>(pnl_base_buf.ptr),
        pnl_base_buf.shape[0]
    );

    py::buffer_info day_return_buf = day_return_window_arr.request();
    if (day_return_buf.ndim != 2) {
        throw std::invalid_argument("day_return_window must be a 2D array.");
    }
    Map<const RowMajorMatrixXd> day_return_window(
        static_cast<const double*>(day_return_buf.ptr),
        day_return_buf.shape[0],
        day_return_buf.shape[1]
    );

    const int num_scores = static_cast<int>(score_list.size());
    if (static_cast<int>(candidate_formulas.size()) != num_scores) {
        throw std::invalid_argument("candidate_formulas and score_list size mismatch.");
    }
    if (start_idx < 0 || end_idx <= start_idx || end_idx > forward_return.rows()) {
        throw std::invalid_argument("invalid window indices.");
    }
    if (day_return_window.rows() != (end_idx - start_idx) || day_return_window.cols() != forward_return.cols()) {
        throw std::invalid_argument("day_return_window shape mismatch.");
    }
    if (pnl_base_window.size() != (end_idx - start_idx)) {
        throw std::invalid_argument("pnl_base_window length mismatch.");
    }
    if (static_cast<int>(dates.size()) != (end_idx - start_idx)) {
        throw std::invalid_argument("dates length mismatch.");
    }

    std::vector<SignalMatrixView> score_views;
    score_views.reserve(num_scores);
    for (int i = 0; i < num_scores; ++i) {
        auto view = get_signal_matrix_view(score_list[i], "score_list");
        if (view.rows != forward_return.rows() || view.cols != forward_return.cols()) {
            throw std::invalid_argument("All scores must match forward_return shape.");
        }
        score_views.push_back(view);
    }

    SignalMatrixView mask_view;
    const bool* mask_ptr = nullptr;
    if (!trade_filter_obj.is_none()) {
        py::array mask_arr = trade_filter_obj.cast<py::array>();
        py::buffer_info mask_buf = mask_arr.request();
        if (mask_buf.ndim != 2) {
            throw std::invalid_argument("trade_filter must be a 2D array.");
        }
        const auto itemsize = static_cast<py::ssize_t>(mask_buf.itemsize);
        const auto expected_row_stride = static_cast<py::ssize_t>(mask_buf.shape[1]) * itemsize;
        if (mask_buf.strides[1] != itemsize || mask_buf.strides[0] != expected_row_stride) {
            throw std::invalid_argument("trade_filter must be C-contiguous.");
        }
        const auto fmt_bool = py::format_descriptor<bool>::format();
        if (mask_buf.format != fmt_bool) {
            throw std::invalid_argument("trade_filter must have dtype bool.");
        }
        mask_view.ptr = mask_buf.ptr;
        mask_view.rows = static_cast<Eigen::Index>(mask_buf.shape[0]);
        mask_view.cols = static_cast<Eigen::Index>(mask_buf.shape[1]);
        mask_ptr = static_cast<const bool*>(mask_view.ptr);
        if (mask_view.rows != forward_return.rows() || mask_view.cols != forward_return.cols()) {
            throw std::invalid_argument("trade_filter shape mismatch.");
        }
    }

    std::vector<MetricsResult> all_results(num_scores);
    py::gil_scoped_release release_gil;

#pragma omp parallel for schedule(static)
    for (int i = 0; i < num_scores; ++i) {
        const auto& view = score_views[i];
        if (view.is_float16) {
            all_results[i] = calculate_single_formula_metrics_from_top_n_score(
                static_cast<const uint16_t*>(view.ptr),
                mask_ptr,
                view.rows,
                view.cols,
                n,
                forward_return,
                T,
                fee,
                start_idx,
                end_idx,
                pnl_base_window,
                day_return_window,
                dates,
                dataperyear,
                candidate_formulas[i]
            );
        } else if (view.is_float32) {
            all_results[i] = calculate_single_formula_metrics_from_top_n_score(
                static_cast<const float*>(view.ptr),
                mask_ptr,
                view.rows,
                view.cols,
                n,
                forward_return,
                T,
                fee,
                start_idx,
                end_idx,
                pnl_base_window,
                day_return_window,
                dates,
                dataperyear,
                candidate_formulas[i]
            );
        } else {
            all_results[i] = calculate_single_formula_metrics_from_top_n_score(
                static_cast<const double*>(view.ptr),
                mask_ptr,
                view.rows,
                view.cols,
                n,
                forward_return,
                T,
                fee,
                start_idx,
                end_idx,
                pnl_base_window,
                day_return_window,
                dates,
                dataperyear,
                candidate_formulas[i]
            );
        }
    }
    return all_results;
}

std::vector<MetricsResult> run_scores_to_metrics_threshold(
    const std::vector<std::string>& candidate_formulas,
    const std::vector<py::array>& score_list,
    py::object trade_filter_obj,
    double threshold,
    bool greater_than,
    py::array_t<double> forward_return_arr,
    int T,
    double fee,
    int start_idx,
    int end_idx,
    py::array_t<double> pnl_base_window_arr,
    py::array_t<double> day_return_window_arr,
    const std::vector<long>& dates,
    int dataperyear
) {
    py::buffer_info fwd_ret_buf = forward_return_arr.request();
    if (fwd_ret_buf.ndim != 2) {
        throw std::invalid_argument("forward_return must be a 2D array.");
    }
    Map<const RowMajorMatrixXd> forward_return(
        static_cast<const double*>(fwd_ret_buf.ptr),
        fwd_ret_buf.shape[0],
        fwd_ret_buf.shape[1]
    );

    py::buffer_info pnl_base_buf = pnl_base_window_arr.request();
    if (pnl_base_buf.ndim != 2 || pnl_base_buf.shape[1] != 1) {
        throw std::invalid_argument("pnl_base_window must be a 2D column vector.");
    }
    Map<const VectorXd> pnl_base_window(
        static_cast<const double*>(pnl_base_buf.ptr),
        pnl_base_buf.shape[0]
    );

    py::buffer_info day_return_buf = day_return_window_arr.request();
    if (day_return_buf.ndim != 2) {
        throw std::invalid_argument("day_return_window must be a 2D array.");
    }
    Map<const RowMajorMatrixXd> day_return_window(
        static_cast<const double*>(day_return_buf.ptr),
        day_return_buf.shape[0],
        day_return_buf.shape[1]
    );

    const int num_scores = static_cast<int>(score_list.size());
    if (static_cast<int>(candidate_formulas.size()) != num_scores) {
        throw std::invalid_argument("candidate_formulas and score_list size mismatch.");
    }
    if (start_idx < 0 || end_idx <= start_idx || end_idx > forward_return.rows()) {
        throw std::invalid_argument("invalid window indices.");
    }
    if (day_return_window.rows() != (end_idx - start_idx) || day_return_window.cols() != forward_return.cols()) {
        throw std::invalid_argument("day_return_window shape mismatch.");
    }
    if (pnl_base_window.size() != (end_idx - start_idx)) {
        throw std::invalid_argument("pnl_base_window length mismatch.");
    }
    if (static_cast<int>(dates.size()) != (end_idx - start_idx)) {
        throw std::invalid_argument("dates length mismatch.");
    }

    std::vector<SignalMatrixView> score_views;
    score_views.reserve(num_scores);
    for (int i = 0; i < num_scores; ++i) {
        auto view = get_signal_matrix_view(score_list[i], "score_list");
        if (view.rows != forward_return.rows() || view.cols != forward_return.cols()) {
            throw std::invalid_argument("All scores must match forward_return shape.");
        }
        score_views.push_back(view);
    }

    SignalMatrixView mask_view;
    const bool* mask_ptr = nullptr;
    if (!trade_filter_obj.is_none()) {
        py::array mask_arr = trade_filter_obj.cast<py::array>();
        py::buffer_info mask_buf = mask_arr.request();
        if (mask_buf.ndim != 2) {
            throw std::invalid_argument("trade_filter must be a 2D array.");
        }
        const auto itemsize = static_cast<py::ssize_t>(mask_buf.itemsize);
        const auto expected_row_stride = static_cast<py::ssize_t>(mask_buf.shape[1]) * itemsize;
        if (mask_buf.strides[1] != itemsize || mask_buf.strides[0] != expected_row_stride) {
            throw std::invalid_argument("trade_filter must be C-contiguous.");
        }
        const auto fmt_bool = py::format_descriptor<bool>::format();
        if (mask_buf.format != fmt_bool) {
            throw std::invalid_argument("trade_filter must have dtype bool.");
        }
        mask_view.ptr = mask_buf.ptr;
        mask_view.rows = static_cast<Eigen::Index>(mask_buf.shape[0]);
        mask_view.cols = static_cast<Eigen::Index>(mask_buf.shape[1]);
        mask_ptr = static_cast<const bool*>(mask_view.ptr);
        if (mask_view.rows != forward_return.rows() || mask_view.cols != forward_return.cols()) {
            throw std::invalid_argument("trade_filter shape mismatch.");
        }
    }

    std::vector<MetricsResult> all_results(num_scores);
    py::gil_scoped_release release_gil;

#pragma omp parallel for schedule(static)
    for (int i = 0; i < num_scores; ++i) {
        const auto& view = score_views[i];
        if (view.is_float16) {
            all_results[i] = calculate_single_formula_metrics_from_threshold_score(
                static_cast<const uint16_t*>(view.ptr),
                mask_ptr,
                view.rows,
                view.cols,
                threshold,
                greater_than,
                forward_return,
                T,
                fee,
                start_idx,
                end_idx,
                pnl_base_window,
                day_return_window,
                dates,
                dataperyear,
                candidate_formulas[i]
            );
        } else if (view.is_float32) {
            all_results[i] = calculate_single_formula_metrics_from_threshold_score(
                static_cast<const float*>(view.ptr),
                mask_ptr,
                view.rows,
                view.cols,
                threshold,
                greater_than,
                forward_return,
                T,
                fee,
                start_idx,
                end_idx,
                pnl_base_window,
                day_return_window,
                dates,
                dataperyear,
                candidate_formulas[i]
            );
        } else {
            all_results[i] = calculate_single_formula_metrics_from_threshold_score(
                static_cast<const double*>(view.ptr),
                mask_ptr,
                view.rows,
                view.cols,
                threshold,
                greater_than,
                forward_return,
                T,
                fee,
                start_idx,
                end_idx,
                pnl_base_window,
                day_return_window,
                dates,
                dataperyear,
                candidate_formulas[i]
            );
        }
    }
    return all_results;
}

std::vector<MetricsResult> run_scores_to_metrics_top_n_full(
    const std::vector<std::string>& candidate_formulas,
    const std::vector<py::array>& score_list,
    py::object trade_filter_obj,
    int n,
    py::array_t<double> forward_return_arr,
    int T,
    double fee,
    int start_idx,
    int end_idx,
    py::array_t<double> pnl_base_full_arr,
    const std::vector<long>& dates_full,
    int dataperyear
) {
    py::buffer_info fwd_ret_buf = forward_return_arr.request();
    if (fwd_ret_buf.ndim != 2) {
        throw std::invalid_argument("forward_return must be a 2D array.");
    }
    Map<const RowMajorMatrixXd> forward_return(
        static_cast<const double*>(fwd_ret_buf.ptr),
        fwd_ret_buf.shape[0],
        fwd_ret_buf.shape[1]
    );

    py::buffer_info pnl_base_buf = pnl_base_full_arr.request();
    if (pnl_base_buf.ndim != 2 || pnl_base_buf.shape[1] != 1) {
        throw std::invalid_argument("pnl_base_full must be a 2D column vector.");
    }
    Map<const VectorXd> pnl_base_full(
        static_cast<const double*>(pnl_base_buf.ptr),
        pnl_base_buf.shape[0]
    );

    const int num_scores = static_cast<int>(score_list.size());
    if (static_cast<int>(candidate_formulas.size()) != num_scores) {
        throw std::invalid_argument("candidate_formulas and score_list size mismatch.");
    }
    if (start_idx < 0 || end_idx <= start_idx || end_idx > forward_return.rows()) {
        throw std::invalid_argument("invalid window indices.");
    }
    if (pnl_base_full.size() != forward_return.rows()) {
        throw std::invalid_argument("pnl_base_full length mismatch.");
    }
    if (static_cast<int>(dates_full.size()) != forward_return.rows()) {
        throw std::invalid_argument("dates_full length mismatch.");
    }

    std::vector<SignalMatrixView> score_views;
    score_views.reserve(num_scores);
    for (int i = 0; i < num_scores; ++i) {
        auto view = get_signal_matrix_view(score_list[i], "score_list");
        if (view.rows != forward_return.rows() || view.cols != forward_return.cols()) {
            throw std::invalid_argument("All scores must match forward_return shape.");
        }
        score_views.push_back(view);
    }

    const bool* mask_ptr = nullptr;
    if (!trade_filter_obj.is_none()) {
        py::array mask_arr = trade_filter_obj.cast<py::array>();
        py::buffer_info mask_buf = mask_arr.request();
        if (mask_buf.ndim != 2) {
            throw std::invalid_argument("trade_filter must be a 2D array.");
        }
        const auto itemsize = static_cast<py::ssize_t>(mask_buf.itemsize);
        const auto expected_row_stride = static_cast<py::ssize_t>(mask_buf.shape[1]) * itemsize;
        if (mask_buf.strides[1] != itemsize || mask_buf.strides[0] != expected_row_stride) {
            throw std::invalid_argument("trade_filter must be C-contiguous.");
        }
        const auto fmt_bool = py::format_descriptor<bool>::format();
        if (mask_buf.format != fmt_bool) {
            throw std::invalid_argument("trade_filter must have dtype bool.");
        }
        mask_ptr = static_cast<const bool*>(mask_buf.ptr);
        if (mask_buf.shape[0] != forward_return.rows() || mask_buf.shape[1] != forward_return.cols()) {
            throw std::invalid_argument("trade_filter shape mismatch.");
        }
    }

    const Eigen::Index window_len = static_cast<Eigen::Index>(end_idx - start_idx);
    const VectorXd pnl_base_window = pnl_base_full.segment(start_idx, window_len);
    const RowMajorMatrixXd day_return_window = forward_return.middleRows(start_idx, window_len);
    std::vector<long> dates_window(dates_full.begin() + start_idx, dates_full.begin() + end_idx);

    std::vector<MetricsResult> all_results(num_scores);
    py::gil_scoped_release release_gil;

#pragma omp parallel for schedule(static)
    for (int i = 0; i < num_scores; ++i) {
        const auto& view = score_views[i];
        if (view.is_float16) {
            all_results[i] = calculate_single_formula_metrics_from_top_n_score(
                static_cast<const uint16_t*>(view.ptr),
                mask_ptr,
                view.rows,
                view.cols,
                n,
                forward_return,
                T,
                fee,
                start_idx,
                end_idx,
                pnl_base_window,
                day_return_window,
                dates_window,
                dataperyear,
                candidate_formulas[i]
            );
        } else if (view.is_float32) {
            all_results[i] = calculate_single_formula_metrics_from_top_n_score(
                static_cast<const float*>(view.ptr),
                mask_ptr,
                view.rows,
                view.cols,
                n,
                forward_return,
                T,
                fee,
                start_idx,
                end_idx,
                pnl_base_window,
                day_return_window,
                dates_window,
                dataperyear,
                candidate_formulas[i]
            );
        } else {
            all_results[i] = calculate_single_formula_metrics_from_top_n_score(
                static_cast<const double*>(view.ptr),
                mask_ptr,
                view.rows,
                view.cols,
                n,
                forward_return,
                T,
                fee,
                start_idx,
                end_idx,
                pnl_base_window,
                day_return_window,
                dates_window,
                dataperyear,
                candidate_formulas[i]
            );
        }
    }
    return all_results;
}

std::vector<MetricsResult> run_scores_to_metrics_threshold_full(
    const std::vector<std::string>& candidate_formulas,
    const std::vector<py::array>& score_list,
    py::object trade_filter_obj,
    double threshold,
    bool greater_than,
    py::array_t<double> forward_return_arr,
    int T,
    double fee,
    int start_idx,
    int end_idx,
    py::array_t<double> pnl_base_full_arr,
    const std::vector<long>& dates_full,
    int dataperyear
) {
    py::buffer_info fwd_ret_buf = forward_return_arr.request();
    if (fwd_ret_buf.ndim != 2) {
        throw std::invalid_argument("forward_return must be a 2D array.");
    }
    Map<const RowMajorMatrixXd> forward_return(
        static_cast<const double*>(fwd_ret_buf.ptr),
        fwd_ret_buf.shape[0],
        fwd_ret_buf.shape[1]
    );

    py::buffer_info pnl_base_buf = pnl_base_full_arr.request();
    if (pnl_base_buf.ndim != 2 || pnl_base_buf.shape[1] != 1) {
        throw std::invalid_argument("pnl_base_full must be a 2D column vector.");
    }
    Map<const VectorXd> pnl_base_full(
        static_cast<const double*>(pnl_base_buf.ptr),
        pnl_base_buf.shape[0]
    );

    const int num_scores = static_cast<int>(score_list.size());
    if (static_cast<int>(candidate_formulas.size()) != num_scores) {
        throw std::invalid_argument("candidate_formulas and score_list size mismatch.");
    }
    if (start_idx < 0 || end_idx <= start_idx || end_idx > forward_return.rows()) {
        throw std::invalid_argument("invalid window indices.");
    }
    if (pnl_base_full.size() != forward_return.rows()) {
        throw std::invalid_argument("pnl_base_full length mismatch.");
    }
    if (static_cast<int>(dates_full.size()) != forward_return.rows()) {
        throw std::invalid_argument("dates_full length mismatch.");
    }

    std::vector<SignalMatrixView> score_views;
    score_views.reserve(num_scores);
    for (int i = 0; i < num_scores; ++i) {
        auto view = get_signal_matrix_view(score_list[i], "score_list");
        if (view.rows != forward_return.rows() || view.cols != forward_return.cols()) {
            throw std::invalid_argument("All scores must match forward_return shape.");
        }
        score_views.push_back(view);
    }

    const bool* mask_ptr = nullptr;
    if (!trade_filter_obj.is_none()) {
        py::array mask_arr = trade_filter_obj.cast<py::array>();
        py::buffer_info mask_buf = mask_arr.request();
        if (mask_buf.ndim != 2) {
            throw std::invalid_argument("trade_filter must be a 2D array.");
        }
        const auto itemsize = static_cast<py::ssize_t>(mask_buf.itemsize);
        const auto expected_row_stride = static_cast<py::ssize_t>(mask_buf.shape[1]) * itemsize;
        if (mask_buf.strides[1] != itemsize || mask_buf.strides[0] != expected_row_stride) {
            throw std::invalid_argument("trade_filter must be C-contiguous.");
        }
        const auto fmt_bool = py::format_descriptor<bool>::format();
        if (mask_buf.format != fmt_bool) {
            throw std::invalid_argument("trade_filter must have dtype bool.");
        }
        mask_ptr = static_cast<const bool*>(mask_buf.ptr);
        if (mask_buf.shape[0] != forward_return.rows() || mask_buf.shape[1] != forward_return.cols()) {
            throw std::invalid_argument("trade_filter shape mismatch.");
        }
    }

    const Eigen::Index window_len = static_cast<Eigen::Index>(end_idx - start_idx);
    const VectorXd pnl_base_window = pnl_base_full.segment(start_idx, window_len);
    const RowMajorMatrixXd day_return_window = forward_return.middleRows(start_idx, window_len);
    std::vector<long> dates_window(dates_full.begin() + start_idx, dates_full.begin() + end_idx);

    std::vector<MetricsResult> all_results(num_scores);
    py::gil_scoped_release release_gil;

#pragma omp parallel for schedule(static)
    for (int i = 0; i < num_scores; ++i) {
        const auto& view = score_views[i];
        if (view.is_float16) {
            all_results[i] = calculate_single_formula_metrics_from_threshold_score(
                static_cast<const uint16_t*>(view.ptr),
                mask_ptr,
                view.rows,
                view.cols,
                threshold,
                greater_than,
                forward_return,
                T,
                fee,
                start_idx,
                end_idx,
                pnl_base_window,
                day_return_window,
                dates_window,
                dataperyear,
                candidate_formulas[i]
            );
        } else if (view.is_float32) {
            all_results[i] = calculate_single_formula_metrics_from_threshold_score(
                static_cast<const float*>(view.ptr),
                mask_ptr,
                view.rows,
                view.cols,
                threshold,
                greater_than,
                forward_return,
                T,
                fee,
                start_idx,
                end_idx,
                pnl_base_window,
                day_return_window,
                dates_window,
                dataperyear,
                candidate_formulas[i]
            );
        } else {
            all_results[i] = calculate_single_formula_metrics_from_threshold_score(
                static_cast<const double*>(view.ptr),
                mask_ptr,
                view.rows,
                view.cols,
                threshold,
                greater_than,
                forward_return,
                T,
                fee,
                start_idx,
                end_idx,
                pnl_base_window,
                day_return_window,
                dates_window,
                dataperyear,
                candidate_formulas[i]
            );
        }
    }
    return all_results;
}



PYBIND11_MODULE(_backtest_native, m) {
    m.doc() = "C++ high-performance backtesting engine";
    py::class_<MetricsResult>(m, "MetricsResult", py::module_local())
        .def(py::init<>())
        .def_readwrite("formula", &MetricsResult::formula)
        .def_readwrite("strategy_total_return", &MetricsResult::total_return_strategy)
        .def_readwrite("strategy_annualized_return", &MetricsResult::annualized_return_strategy)
        .def_readwrite("strategy_max_drawdown", &MetricsResult::max_drawdown_strategy)
        .def_readwrite("strategy_sharpe_ratio", &MetricsResult::sharpe_ratio_strategy)
        .def_readwrite("strategy_calmar_ratio", &MetricsResult::calmar_ratio_strategy)
        .def_readwrite("strategy_ulcer_index", &MetricsResult::ulcer_index_strategy)
        .def_readwrite("strategy_upi", &MetricsResult::upi_strategy)
        .def_readwrite("alpha", &MetricsResult::alpha)
        .def_readwrite("ir", &MetricsResult::ir)
        .def_readwrite("relative_winrate", &MetricsResult::relative_winrate)
        .def_readwrite("absolute_winrate", &MetricsResult::absolute_winrate)
        .def_readwrite("weekly_relative_winrate", &MetricsResult::weekly_relative_winrate)
        .def_readwrite("weekly_absolute_winrate", &MetricsResult::weekly_absolute_winrate)
        .def_readwrite("monthly_relative_winrate", &MetricsResult::monthly_relative_winrate)
        .def_readwrite("monthly_absolute_winrate", &MetricsResult::monthly_absolute_winrate)
        .def_readwrite("trade_winrate", &MetricsResult::trade_winrate)
        .def_readwrite("trades_count", &MetricsResult::trades_count)
        .def_readwrite("avg_profit", &MetricsResult::avg_profit)
        .def_readwrite("avg_loss", &MetricsResult::avg_loss)
        .def_readwrite("profit_loss_ratio", &MetricsResult::profit_loss_ratio)
        .def_readwrite("avg_holding_days", &MetricsResult::avg_holding_days)
        .def("__repr__",
             [](const MetricsResult &r) { return "<MetricsResult for formula '" + r.formula + "'>"; });


    py::class_<PnlGenerationResult>(m, "PnlGenerationResult", py::module_local())
        .def(py::init<>())
        .def_property_readonly("pnl", [](const PnlGenerationResult& r) {
            return vector_to_numpy(r.pnl_log);
        })
        .def_property_readonly("signal_freq", [](const PnlGenerationResult& r) {
            return matrix_to_numpy(r.signal_freq);
        })
        .def_readwrite("avg_turnover", &PnlGenerationResult::avg_turnover)
        .def_readwrite("source_index", &PnlGenerationResult::source_index)
        .def("__repr__",
            [](const PnlGenerationResult& r) {
                return "<PnlGenerationResult for source index " + std::to_string(r.source_index) + ">";
            });

    m.def("run_signal_to_pnl", &run_signal_to_pnl,
        "Run signal-to-pnl calculation for a batch of signals in parallel",
        py::arg("signal_list"), py::arg("forward_return"), py::arg("T"), py::arg("fee"));
    m.def("run_build_masked_top_n_signals", &run_build_masked_top_n_signals,
        "Build masked top-n signals for a batch of score matrices",
        py::arg("score_list"), py::arg("trade_filter"), py::arg("n"));
    m.def("run_build_masked_threshold_signals", &run_build_masked_threshold_signals,
        "Build masked threshold signals for a batch of score matrices",
        py::arg("score_list"), py::arg("trade_filter"), py::arg("threshold"), py::arg("greater_than"));
    m.def("run_signal_to_metrics", &run_signal_to_metrics,
        "Run signal-to-metrics calculation for a batch of signals in parallel",
        py::arg("candidate_formulas"), py::arg("signal_list"), py::arg("forward_return"),
        py::arg("T"), py::arg("fee"), py::arg("start_idx"), py::arg("end_idx"),
        py::arg("pnl_base_window"), py::arg("day_return_window"), py::arg("dates"), py::arg("dataperyear"));
    m.def("run_scores_to_metrics_top_n", &run_scores_to_metrics_top_n,
        "Run score->top_n_signal->metrics in C++ for a batch",
        py::arg("candidate_formulas"), py::arg("score_list"), py::arg("trade_filter"), py::arg("n"),
        py::arg("forward_return"), py::arg("T"), py::arg("fee"), py::arg("start_idx"), py::arg("end_idx"),
        py::arg("pnl_base_window"), py::arg("day_return_window"), py::arg("dates"), py::arg("dataperyear"));
    m.def("run_scores_to_metrics_threshold", &run_scores_to_metrics_threshold,
        "Run score->threshold_signal->metrics in C++ for a batch",
        py::arg("candidate_formulas"), py::arg("score_list"), py::arg("trade_filter"),
        py::arg("threshold"), py::arg("greater_than"),
        py::arg("forward_return"), py::arg("T"), py::arg("fee"), py::arg("start_idx"), py::arg("end_idx"),
        py::arg("pnl_base_window"), py::arg("day_return_window"), py::arg("dates"), py::arg("dataperyear"));
    m.def("run_scores_to_metrics_top_n_full", &run_scores_to_metrics_top_n_full,
        "Run score->top_n_signal->metrics in C++ for a full score window",
        py::arg("candidate_formulas"), py::arg("score_list"), py::arg("trade_filter"), py::arg("n"),
        py::arg("forward_return"), py::arg("T"), py::arg("fee"), py::arg("start_idx"), py::arg("end_idx"),
        py::arg("pnl_base_full"), py::arg("dates_full"), py::arg("dataperyear"));
    m.def("run_scores_to_metrics_threshold_full", &run_scores_to_metrics_threshold_full,
        "Run score->threshold_signal->metrics in C++ for a full score window",
        py::arg("candidate_formulas"), py::arg("score_list"), py::arg("trade_filter"),
        py::arg("threshold"), py::arg("greater_than"),
        py::arg("forward_return"), py::arg("T"), py::arg("fee"), py::arg("start_idx"), py::arg("end_idx"),
        py::arg("pnl_base_full"), py::arg("dates_full"), py::arg("dataperyear"));


    m.def("run_chunk_analysis", &run_walk_forward_chunk,
          "Run backtest analysis for a chunk of data in parallel using C++ and OpenMP",
          py::arg("candidate_formulas"), py::arg("pnl_window_list"), py::arg("signal_freq_window_list"),
          py::arg("pnl_base_window"), py::arg("day_return_train"), py::arg("dates"), py::arg("dataperyear"), py::arg("fee"));
}
