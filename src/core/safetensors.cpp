#include "mlip/safetensors.hpp"

#include <nlohmann/json.hpp>

#include <cstring>
#include <fstream>
#include <stdexcept>

namespace mlip {

SafeTensors::SafeTensors(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("safetensors: cannot open '" + path + "'");

  uint64_t header_len = 0;
  in.read(reinterpret_cast<char*>(&header_len), 8);
  if (!in) throw std::runtime_error("safetensors: truncated header length in '" + path + "'");

  std::string header_str(header_len, '\0');
  in.read(header_str.data(), static_cast<std::streamsize>(header_len));
  if (!in) throw std::runtime_error("safetensors: truncated header in '" + path + "'");

  const auto header = nlohmann::json::parse(header_str);
  const std::streamoff data_base = static_cast<std::streamoff>(8 + header_len);

  in.seekg(0, std::ios::end);
  const std::streamoff file_size = in.tellg();
  if (file_size < data_base)
    throw std::runtime_error("safetensors: invalid file size in '" + path + "'");
  const std::size_t payload_size = static_cast<std::size_t>(file_size - data_base);
  std::vector<char> payload(payload_size);
  in.seekg(data_base, std::ios::beg);
  if (payload_size > 0) {
    in.read(payload.data(), static_cast<std::streamsize>(payload_size));
    if (!in) throw std::runtime_error("safetensors: failed reading payload in '" + path + "'");
  }

  for (auto it = header.begin(); it != header.end(); ++it) {
    if (it.key() == "__metadata__") continue;
    const auto& info = it.value();
    const std::string dtype = info.at("dtype").get<std::string>();
    Tensor t;
    t.shape = info.at("shape").get<std::vector<int64_t>>();
    const auto offsets = info.at("data_offsets").get<std::vector<std::size_t>>();
    if (offsets.size() != 2)
      throw std::runtime_error("safetensors: invalid data_offsets for '" + it.key() + "'");
    const std::size_t begin = offsets[0];
    const std::size_t end = offsets[1];
    if (begin > end || end > payload_size)
      throw std::runtime_error("safetensors: out-of-bounds data_offsets for '" + it.key() + "'");
    const int64_t n = t.numel();
    t.data.resize(static_cast<std::size_t>(n));

    if (dtype == "F32") {
      if (end - begin != static_cast<std::size_t>(n) * 4)
        throw std::runtime_error("safetensors: size mismatch for F32 tensor '" + it.key() + "'");
      const char* p = payload.data() + begin;
      for (int64_t i = 0; i < n; ++i) {
        float v = 0.0f;
        std::memcpy(&v, p + i * 4, 4);
        t.data[static_cast<std::size_t>(i)] = static_cast<double>(v);
      }
    } else if (dtype == "F64") {
      if (end - begin != static_cast<std::size_t>(n) * 8)
        throw std::runtime_error("safetensors: size mismatch for F64 tensor '" + it.key() + "'");
      if (n > 0) std::memcpy(t.data.data(), payload.data() + begin, static_cast<std::size_t>(n) * 8);
    } else {
      throw std::runtime_error("safetensors: unsupported dtype '" + dtype + "' for '" + it.key() + "'");
    }
    tensors_.emplace(it.key(), std::move(t));
  }
}

const Tensor& SafeTensors::at(const std::string& name) const {
  auto it = tensors_.find(name);
  if (it == tensors_.end()) throw std::runtime_error("safetensors: missing tensor '" + name + "'");
  return it->second;
}

}  // namespace mlip
