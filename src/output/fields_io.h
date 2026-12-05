// Field files: every rank writes its own owned points to its own file, so no
// rank has to collect the whole grid. scripts/fields.py puts them together.
//
// File format: one line of JSON (the header), then the raw numbers of each
// saved variable in turn, owned points only, i fastest. The header says which
// variables were saved and whether they are doubles ("f8") or floats ("f4").
#pragma once
#include <string>
#include <vector>

#include "mesh/grid.h"

// which: indices of the variables to save (empty = all of them).
// single: save as 4-byte floats, half the disk space (for movies only).
void write_fields(const std::string& dir, int step, double t, const Block& b, const Fields& u,
                  const std::vector<std::string>& names, const std::vector<int>& which = {},
                  bool single = false);

// Creates a directory (and parents). Only rank 0 calls it, then barrier.
void make_dir(const std::string& dir);
