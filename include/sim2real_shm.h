/* Lock-free SPSC Shared Memory Ring ABI for sim2real-core (C11 / C++17, L1d-resident ~21.3 KiB).
 * Matches crates/sim2real-cli/src/shm_ring.rs byte-for-byte with 64-byte cache-line alignment. */
#ifndef SIM2REAL_SHM_H
#define SIM2REAL_SHM_H

#include <stdint.h>
/* Compile with `-I crates/sim2real-ffi/include` or include relative to repo root: */
#include "../crates/sim2real-ffi/include/sim2real_core.h"

#ifdef __cplusplus
#include <atomic>
#define S2R_ATOMIC_U64 std::atomic<uint64_t>
#define S2R_ALIGNAS(n) alignas(n)
extern "C" {
#else
#include <stdatomic.h>
#include <stdalign.h>
#define S2R_ATOMIC_U64 _Atomic uint64_t
#define S2R_ALIGNAS(n) _Alignas(n)
#endif

#define SIM2REAL_SHM_MAGIC   0x5332525F53484D31ULL /* "S2R_SHM1" */
#define SIM2REAL_SHM_VERSION 1U
#define SIM2REAL_SHM_CAP     64U
#define SIM2REAL_SHM_MASK    (SIM2REAL_SHM_CAP - 1U)

typedef struct {
    S2R_ALIGNAS(64) uint64_t magic;
    uint32_t version;
    uint32_t capacity;
    uint32_t input_bytes;
    uint32_t output_bytes;
    uint8_t  _pad[40];
} Sim2RealShmHeader;

typedef struct {
    S2R_ALIGNAS(64) S2R_ATOMIC_U64 value;
    uint8_t                        _pad[56];
} Sim2RealCacheAlignedIndex;

/* Total size: 5*64 (320B) + 64*184 (11776B) + 64*152 (9728B) = 21,824 B (~21.3 KiB L1d). */
typedef struct {
    S2R_ALIGNAS(64) Sim2RealShmHeader hdr;
    Sim2RealCacheAlignedIndex cmd_head; /* Written by Producer (Release), read by RT Core (Acquire) */
    Sim2RealCacheAlignedIndex cmd_tail; /* Written by RT Core (Release), read by Producer (Acquire) */
    Sim2RealCacheAlignedIndex out_head; /* Written by RT Core (Release), read by Consumer (Acquire) */
    Sim2RealCacheAlignedIndex out_tail; /* Written by Consumer (Release), read by RT Core (Acquire) */
    ControlStepInput          cmd_slots[SIM2REAL_SHM_CAP];
    ControlStepOutput         out_slots[SIM2REAL_SHM_CAP];
} Sim2RealShmRing;

#ifdef __cplusplus
}
#endif

#endif /* SIM2REAL_SHM_H */
