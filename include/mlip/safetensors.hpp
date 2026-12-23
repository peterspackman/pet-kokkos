#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mlip {

struct Tensor {
  std::vector<int64_t> shape;
  std::vector<double> data;  // row-major, promoted to double

  int64_t numel() const {
    int64_t n = 1;
    for (auto s : shape) n *= s;
    return n;
  }
  int64_t dim(int i) const { return shape.at(i); }
  int ndim() const { return static_cast<int>(shape.size()); }
};

class SafeTensors {
 public:
  explicit SafeTensors(const std::string& path);
  bool has(const std::string& name) const { return tensors_.count(name) > 0; }
  const Tensor& at(const std::string& name) const;
  std::size_t size() const { return tensors_.size(); }

 private:
  std::unordered_map<std::string, Tensor> tensors_;
};

}  // namespace mlip
