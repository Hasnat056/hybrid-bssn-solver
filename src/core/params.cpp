#include "core/params.h"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>

#include "core/par.h"

static std::string trim(const std::string& s) {
  size_t a = s.find_first_not_of(" \t\r\n");
  if (a == std::string::npos) return "";
  size_t b = s.find_last_not_of(" \t\r\n");
  return s.substr(a, b - a + 1);
}

void Params::parse(const std::string& text) {
  std::istringstream in(text);
  std::string line;
  while (std::getline(in, line)) {
    size_t hash = line.find('#');
    if (hash != std::string::npos) line = line.substr(0, hash);
    size_t eq = line.find('=');
    if (eq == std::string::npos) {
      // A line with no '=' is almost always a typo (e.g. a command-line
      // override written as `n 32 32 32` instead of `n="32 32 32"`).
      // Silently skipping it used to lose the setting entirely, so warn.
      if (!trim(line).empty() && par::rank() == 0)
        std::fprintf(stderr, "warning: ignoring parameter line without '=': %s\n", trim(line).c_str());
      continue;
    }
    std::string k = trim(line.substr(0, eq));
    if (!k.empty()) kv_[k] = trim(line.substr(eq + 1));
  }
}

Params Params::load(int argc, char** argv) {
  std::string text;
  if (par::rank() == 0) {
    if (argc < 2) par::abort("usage: bssn_mpi <parameter file> [key=value ...]");
    std::ifstream f(argv[1]);
    if (!f) par::abort(std::string("cannot open parameter file ") + argv[1]);
    std::stringstream ss;
    ss << f.rdbuf();
    text = ss.str();
    for (int a = 2; a < argc; ++a) text += std::string("\n") + argv[a];
  }
  par::bcast(text);
  Params p;
  p.parse(text);
  return p;
}

std::string Params::str(const std::string& key, const std::string& def) const {
  auto it = kv_.find(key);
  return it == kv_.end() ? def : it->second;
}

double Params::num(const std::string& key, double def) const {
  auto it = kv_.find(key);
  if (it == kv_.end()) return def;
  // std::stod silently parses a leading-number prefix ("0.25abc" -> 0.25),
  // so require the whole value, after trimming, to be one number.
  const std::string s = trim(it->second);
  try {
    size_t used = 0;
    const double v = std::stod(s, &used);
    if (used != s.size())
      par::abort("parameter " + key + " is not a number (trailing characters after the number): " + it->second);
    return v;
  } catch (const std::exception&) {
    par::abort("parameter " + key + " is not a number: " + it->second);
  }
}

int Params::integer(const std::string& key, int def) const {
  const double v = num(key, def);
  // A fractional value used to be silently truncated (n = 32.5 -> 32).
  if (!std::isfinite(v) || std::floor(v) != v || v < -2147483648.0 || v > 2147483647.0)
    par::abort("parameter " + key + " must be a whole number: " + kv_.at(key));
  return static_cast<int>(v);
}

std::vector<double> Params::list(const std::string& key, const std::vector<double>& def) const {
  auto it = kv_.find(key);
  if (it == kv_.end()) return def;
  // Parse token by token, strictly: the old stream loop stopped at the
  // first unparseable token and silently returned a short list.
  std::vector<double> out;
  std::istringstream in(it->second);
  std::string tok;
  while (in >> tok) {
    try {
      size_t used = 0;
      const double v = std::stod(tok, &used);
      if (used != tok.size())
        par::abort("parameter " + key + " is not a list of numbers (bad token '" + tok + "'): " + it->second);
      out.push_back(v);
    } catch (const std::exception&) {
      par::abort("parameter " + key + " is not a list of numbers (bad token '" + tok + "'): " + it->second);
    }
  }
  return out;
}

std::string Params::dump() const {
  std::string s;
  for (auto& [k, v] : kv_) s += "  " + k + " = " + v + "\n";
  return s;
}
