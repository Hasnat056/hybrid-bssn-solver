// Field files: every rank writes its own owned points to its own file, so no
// rank has to collect the whole grid. scripts/fields.py puts them together.
//
// File format: one line of JSON (the header), then the raw doubles of each
// variable in turn, owned points only, i fastest.
#pragma once
#include <string>
#include <vector>

#include "mesh/grid.h"

void write_fields(const std::string& dir, int step, double t, const Block& b, const Fields& u,
                  const std::vector<std::string>& names);

// Creates a directory (and parents). Only rank 0 calls it, then barrier.
void make_dir(const std::string& dir);
