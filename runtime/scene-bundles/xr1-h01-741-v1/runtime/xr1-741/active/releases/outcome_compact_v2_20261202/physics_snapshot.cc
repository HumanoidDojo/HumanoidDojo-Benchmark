// Lossless snapshots of MuJoCo 3.3.1 mjData, without embedding the model per step.
// The complete fixed buffer, used arena, solver/contact arrays and scalar/vector
// fields are preserved. Pointers are encoded as checked relative offsets.
#include <mujoco/mujoco.h>
#include <mujoco/mjxmacro.h>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace {
thread_local std::string error;
struct Header {
  uint64_t magic;
  uint32_t version;
  uint32_t struct_size;
  uint64_t buffer_size;
  uint64_t arena_capacity;
  uint64_t arena_used;
  int32_t nq, nv, nu, nbody, ngeom, nM;
};
constexpr uint64_t magic = 0x3141544144424747ULL;

template<typename T> void encode(T*& ptr, const void* base, size_t size) {
  if (!ptr) return;
  auto address = reinterpret_cast<uintptr_t>(ptr);
  auto begin = reinterpret_cast<uintptr_t>(base);
  if (address < begin || address > begin + size) throw std::runtime_error("mjData pointer outside its owned allocation");
  ptr = reinterpret_cast<T*>(address - begin + 1);
}
template<typename T> void decode(T*& ptr, void* base, size_t size) {
  if (!ptr) return;
  uintptr_t offset = reinterpret_cast<uintptr_t>(ptr) - 1;
  if (offset > size) throw std::runtime_error("Invalid relative mjData pointer");
  ptr = reinterpret_cast<T*>(reinterpret_cast<uintptr_t>(base) + offset);
}

void check(const mjModel* model, const mjData* data) {
  if (mj_version() != 331) throw std::runtime_error("Snapshot ABI requires MuJoCo 3.3.1");
  if (model->nplugin || data->nplugin || data->threadpool || data->pstack || data->pbase)
    throw std::runtime_error("Snapshot admission excludes plugins, active stack frames and thread pools");
  if (data->parena > data->narena) throw std::runtime_error("Arena usage exceeds capacity");
}
}

extern "C" const char* gb_snapshot_error() { return error.c_str(); }
extern "C" size_t gb_snapshot_size(const mjModel* model, const mjData* data) {
  try { check(model,data); return sizeof(Header)+sizeof(mjData)+data->nbuffer+data->parena; }
  catch (const std::exception& e) { error=e.what(); return 0; }
}
extern "C" int gb_snapshot_pack(const mjModel* model, const mjData* data, void* destination, size_t capacity) {
  try {
    check(model,data);
    size_t size=gb_snapshot_size(model,data);
    if (!size || capacity<size) throw std::runtime_error("Snapshot output buffer too small");
    Header header={magic,331,sizeof(mjData),data->nbuffer,data->narena,data->parena,
      model->nq,model->nv,model->nu,model->nbody,model->ngeom,model->nM};
    mjData copy=*data;
#define X(type,name,dim1,dim2) encode(copy.name,data->buffer,data->nbuffer);
#define XMJV X
    MJDATA_POINTERS
#undef XMJV
#undef X
#define X(type,name,dim1,dim2) encode(copy.name,data->arena,data->narena);
    MJDATA_ARENA_POINTERS
#undef X
    copy.buffer=nullptr;copy.arena=nullptr;
    char* out=static_cast<char*>(destination);
    std::memcpy(out,&header,sizeof(header));out+=sizeof(header);
    std::memcpy(out,&copy,sizeof(copy));out+=sizeof(copy);
    std::memcpy(out,data->buffer,data->nbuffer);out+=data->nbuffer;
    if (data->parena) std::memcpy(out,data->arena,data->parena);
    return 0;
  } catch(const std::exception& e) { error=e.what();return -1; }
}
extern "C" int gb_snapshot_restore(const mjModel* model, mjData* data, const void* source, size_t size) {
  try {
    check(model,data);
    if(size<sizeof(Header)+sizeof(mjData)) throw std::runtime_error("Truncated mjData snapshot");
    Header header;std::memcpy(&header,source,sizeof(header));
    if(header.magic!=magic || header.version!=331 || header.struct_size!=sizeof(mjData))
      throw std::runtime_error("Incompatible mjData snapshot ABI");
    if(header.nq!=model->nq || header.nv!=model->nv || header.nu!=model->nu ||
       header.nbody!=model->nbody || header.ngeom!=model->ngeom || header.nM!=model->nM)
      throw std::runtime_error("Snapshot/model dimensions mismatch");
    if(header.buffer_size!=data->nbuffer || header.arena_capacity!=data->narena || header.arena_used>data->narena ||
       size!=sizeof(Header)+sizeof(mjData)+header.buffer_size+header.arena_used)
      throw std::runtime_error("Snapshot allocation mismatch or truncated payload");
    void* buffer=data->buffer;void* arena=data->arena;
    const char* input=static_cast<const char*>(source)+sizeof(Header);
    mjData restored;std::memcpy(&restored,input,sizeof(restored));input+=sizeof(restored);
    if(restored.nbuffer!=header.buffer_size || restored.parena!=header.arena_used ||
       restored.narena!=header.arena_capacity || restored.nplugin || restored.threadpool || restored.pstack || restored.pbase)
      throw std::runtime_error("Invalid snapshot scalar state");
#define X(type,name,dim1,dim2) decode(restored.name,buffer,header.buffer_size);
#define XMJV X
    MJDATA_POINTERS
#undef XMJV
#undef X
#define X(type,name,dim1,dim2) decode(restored.name,arena,header.arena_capacity);
    MJDATA_ARENA_POINTERS
#undef X
    restored.buffer=buffer;restored.arena=arena;
    std::memcpy(buffer,input,header.buffer_size);input+=header.buffer_size;
    if(header.arena_used) std::memcpy(arena,input,header.arena_used);
    *data=restored;
    return 0;
  } catch(const std::exception& e) { error=e.what();return -1; }
}
