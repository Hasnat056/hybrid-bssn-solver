// Parameter file: one "key = value" per line, '#' starts a comment.
// Rank 0 reads the file and broadcasts it; extra "key=value" command line
// arguments override values from the file.
#pragma once
#include <map>
#include <string>
#include <vector>

class Params {
 public:
  static Params load(int argc, char** argv);

  std::string str(const std::string& key, const std::string& def) const;
  double num(const std::string& key, double def) const;
  int integer(const std::string& key, int def) const;
  std::vector<double> list(const std::string& key, const std::vector<double>& def) const;
  bool has(const std::string& key) const { return kv_.count(key) > 0; }
  std::string dump() const;  // all values, for the log

 private:
  void parse(const std::string& text);
  std::map<std::string, std::string> kv_;
};
