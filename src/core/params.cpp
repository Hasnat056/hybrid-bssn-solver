#include "core/params.h"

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
    if (eq == std::string::npos) continue;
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
  try {
    return std::stod(it->second);
  } catch (...) {
    par::abort("parameter " + key + " is not a number: " + it->second);
  }
}

int Params::integer(const std::string& key, int def) const {
  return static_cast<int>(num(key, def));
}

std::vector<double> Params::list(const std::string& key, const std::vector<double>& def) const {
  auto it = kv_.find(key);
  if (it == kv_.end()) return def;
  std::vector<double> out;
  std::istringstream in(it->second);
  double v;
  while (in >> v) out.push_back(v);
  return out;
}

std::string Params::dump() const {
  std::string s;
  for (auto& [k, v] : kv_) s += "  " + k + " = " + v + "\n";
  return s;
}
