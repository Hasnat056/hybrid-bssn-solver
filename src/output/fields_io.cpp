#include "output/fields_io.h"

#include <cstdio>
#include <filesystem>

#include "core/par.h"

void make_dir(const std::string& dir) {
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  if (ec) par::abort("cannot create directory " + dir + ": " + ec.message());
}

void write_fields(const std::string& dir, int step, double t, const Block& b, const Fields& u,
                  const std::vector<std::string>& names) {
  char fname[512];
  std::snprintf(fname, sizeof fname, "%s/fields_%06d_r%04d.bin", dir.c_str(), step, par::rank());
  FILE* f = std::fopen(fname, "wb");
  if (!f) par::abort(std::string("cannot write ") + fname);

  std::string vars;
  for (size_t v = 0; v < names.size(); ++v) vars += (v ? ",\"" : "\"") + names[v] + "\"";
  std::fprintf(f,
               "{\"step\":%d,\"time\":%.17g,\"rank\":%d,\"gn\":[%d,%d,%d],\"off\":[%d,%d,%d],"
               "\"n\":[%d,%d,%d],\"lo\":[%.17g,%.17g,%.17g],\"dx\":[%.17g,%.17g,%.17g],\"vars\":[%s]}\n",
               step, t, par::rank(), b.gn[0], b.gn[1], b.gn[2], b.off[0], b.off[1], b.off[2], b.n[0], b.n[1],
               b.n[2], b.lo[0], b.lo[1], b.lo[2], b.dx[0], b.dx[1], b.dx[2], vars.c_str());

  for (int v = 0; v < u.nv; ++v) {
    const double* fv = u.var(v);
    for (int k = NG; k < NG + b.n[2]; ++k)
      for (int j = NG; j < NG + b.n[1]; ++j) {
        const double* src = fv + b.idx(NG, j, k);
        std::fwrite(src, sizeof(double), b.n[0], f);
      }
  }
  std::fclose(f);
}
