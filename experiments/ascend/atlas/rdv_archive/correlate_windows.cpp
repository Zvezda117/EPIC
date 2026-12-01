// Streaming RDV70 correlator for the one archived 6 x 8 x 1-bit configuration.
// The Python driver validates recorder headers, channel mapping and clocks.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

using Z = std::complex<double>;
constexpr int stations = 6, bands = 8, nfft = 64, bins = 32, pairs = 21,
              group = 1000;
constexpr double fs = 16e6, tau = 6.283185307179586476925286766559;
constexpr int values = bands * pairs * bins;
struct Station {
  const uint32_t* words;
  long length;
  int kind, offset;
  double epoch, coeff[6], clock0, clock1, clock_epoch;
  double delay(double t) const {
    double d = coeff[5];
    for (int k = 4; k >= 0; --k) d = d * (t - 75000.) + coeff[k];
    return d + clock0 + clock1 * (clock_epoch + t);
  }
};
Z phase(double cycles) {
  double x = -tau * std::remainder(cycles, 1.);
  return Z(std::cos(x), std::sin(x));
}
void fft(std::array<Z, 64>& v, const std::array<Z, 32>& twiddle) {
  for (int width = 2; width <= 64; width *= 2)
    for (int offset = 0; offset < 64; offset += width)
      for (int j = 0; j < width / 2; j++) {
        auto e = v[offset + j],
             o = v[offset + j + width / 2] * twiddle[j * (64 / width)];
        v[offset + j] = e + o;
        v[offset + j + width / 2] = e - o;
      }
}

using Spectra = std::array<std::array<std::array<Z, bins>, bands>, stations>;
using Availability = std::array<bool, stations>;
struct Decoder {
  double lo[bands]{};
  std::array<Station, stations> array{};
  std::array<bool, 20000> mod{};
  std::array<Z, 32> tw{};
  std::array<int, 64> rev{};
  explicit Decoder(const char* metadata) {
    std::ifstream in(metadata);
    for (auto& f : lo) in >> f;

    for (auto& st : array) {
      std::string file;
      in >> file >> st.kind >> st.offset >> st.epoch;
      for (auto& c : st.coeff) in >> c;
      in >> st.clock0 >> st.clock1 >> st.clock_epoch;
      int fd = open(file.c_str(), O_RDONLY);
      struct stat info{};
      if (fd < 0 || fstat(fd, &info) < 0 || (st.kind != 0 && st.kind != 1))
        throw std::runtime_error("station file");
      st.length = info.st_size / 4;
      void* addr = mmap(nullptr, info.st_size, PROT_READ, MAP_SHARED, fd, 0);
      close(fd);
      if (addr == MAP_FAILED) throw std::runtime_error("mmap");
      st.words = static_cast<const uint32_t*>(addr);
    }
    if (!in) throw std::runtime_error("metadata");

    uint32_t state = 65535;
    for (int i = 0; i < 20000; i++) {
      auto tick = [&]() {
        int k =
            ((state >> 10) ^ (state >> 12) ^ (state >> 13) ^ (state >> 15)) & 1;
        state = ((state << 1) | k) & 65535;
        return k;
      };
      mod[i] = tick();
      if (i % 8 == 7) tick();
    }

    for (int k = 0; k < 32; k++) tw[k] = phase(k / 64.);

    for (int i = 0; i < 64; i++) {
      int x = i;
      for (int j = 0; j < 6; j++) {
        rev[i] = rev[i] * 2 + (x & 1);
        x >>= 1;
      }
    }
  }
  ~Decoder() {
    for (auto& st : array)
      if (st.words)
        munmap(const_cast<uint32_t*>(st.words), st.length * sizeof(uint32_t));
  }
  void decode(int center, int frame, Spectra& spec,
              Availability& active) const {
    double t = center - 1. + frame * 64 / fs;
    for (int a = 0; a < stations; a++) {
      auto& st = array[a];
      double d = st.delay(t);
      double delta = st.delay(t + 64 / fs) - d;
      // Use the 0.9 s cut epoch of the independent three-Mark4 replay for
      // subtraction near sub-sample rounding boundaries, including for the
      // full recordings.
      double idx = (t - (st.epoch + 0.9)) * fs - st.delay(t + 32 / fs) * 16.;
      long nearest = std::lrint(idx);
      long first = nearest + 14400000;
      if (first < 0) continue;
      auto word = [&](long s) {
        long f = s / 80000, w = (s % 80000) / 4;
        return st.offset + (st.kind ? f * 20160 + 96 + w : f * 20000 + w);
      };
      if (word(first + 63) >= st.length) continue;
      active[a] = true;
      std::array<uint32_t, 64> packed{};
      std::array<double, 64> sign{};
      for (int s = 0; s < 64; s++) {
        long sample = first + s;
        packed[s] = st.words[word(sample)] >> (2 * (sample % 4));
        sign[s] = st.kind ? (mod[(sample % 80000) / 4] ? -1. : 1.)
                          : ((sample % 80000 < 640) ? 0. : 1.);
      }
      Z fine_step = std::conj(phase((idx - nearest) / fs * 250000.));
      for (int b = 0; b < bands; b++) {
        Z rot = phase(d * lo[b]), step = phase(delta * lo[b] / 64.);
        std::array<Z, 64> volt{};
        int track = 8 * (b % 4) + (b / 4);
        for (int s = 0; s < 64; s++) {
          double level = ((packed[s] >> track) & 1U) ? sign[s] : -sign[s];
          volt[rev[s]] = rot * level;
          rot *= step;
        }
        fft(volt, tw);
        Z fine(1.);
        for (int k = 0; k < bins; k++) {
          spec[a][b][k] = volt[k] * fine;
          fine *= fine_step;
        }
      }
    }
  }
};
// NumPy allocates [256 frequencies, frames, 6 stations] float32 and [frames,6]
// uint8 arrays. Missing station spectra stay zero and the mask retains support.
extern "C" int rdv_decode_block(const char* metadata, int center, int frame0,
                                int nframe, float* real, float* imag,
                                unsigned char* mask) {
  if (frame0 < 0 || nframe < 1 || nframe > 500000 - frame0 || !real || !imag ||
      !mask)
    return 2;
  try {
    Decoder decoder(metadata);
#pragma omp parallel for schedule(static)
    for (int t = 0; t < nframe; t++) {
      Spectra spec{};
      Availability active{};
      decoder.decode(center, frame0 + t, spec, active);
      for (int a = 0; a < stations; a++) {
        mask[t * stations + a] = active[a];
        for (int b = 0; b < bands; b++)
          for (int k = 0; k < bins; k++) {
            auto index = ((b * bins + k) * nframe + t) * stations + a;
            real[index] = static_cast<float>(spec[a][b][k].real());
            imag[index] = static_cast<float>(spec[a][b][k].imag());
          }
      }
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 3;
  }
}
int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "metadata window_center output_prefix\n";
    return 2;
  }
  Decoder decoder(argv[1]);
  int center = std::stoi(argv[2]);
  const int ng = 500000 / group;
  std::vector<Z> sums(ng * values);
  std::vector<uint32_t> counts(ng * pairs);
// Every worker has a disjoint group accumulator. Final reduction is
// deterministic.
#pragma omp parallel for schedule(dynamic)
  for (int g = 0; g < ng; g++) {
    auto* acc = sums.data() + g * values;
    for (int frame = g * group; frame < (g + 1) * group; frame++) {
      Spectra spec{};
      Availability active{};
      decoder.decode(center, frame, spec, active);
      int p = 0;
      for (int a = 0; a < stations; a++)
        for (int c = a; c < stations; c++, p++) {
          if (!active[a] || !active[c]) continue;
          counts[g * pairs + p]++;
          for (int b = 0; b < bands; b++) {
            auto* dest = acc + (p * bands + b) * bins;
            for (int k = 0; k < bins; k++)
              dest[k] += spec[a][b][k] * std::conj(spec[c][b][k]);
          }
        }
    }
  }
  std::array<Z, values> result{};
  std::array<uint32_t, pairs> n{};
  for (int g = 0; g < ng; g++) {
    for (int j = 0; j < values; j++) result[j] += sums[g * values + j];
    for (int p = 0; p < pairs; p++) n[p] += counts[g * pairs + p];
  }
  std::string prefix = argv[3];
  std::ofstream zout(prefix + ".c128", std::ios::binary),
      countout(prefix + ".u32", std::ios::binary);
  zout.write(reinterpret_cast<char*>(result.data()), sizeof(result));
  countout.write(reinterpret_cast<char*>(n.data()), sizeof(n));
  return (zout && countout) ? 0 : 6;
}
