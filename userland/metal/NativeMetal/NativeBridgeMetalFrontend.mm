// SPDX-License-Identifier: MIT
// Native Metal API frontend over the bridge (bridge/NativeMetalObjects.h): the metal2vulkan runtime on Turnip, on the Adreno 740 through
// NativeAdreno. Same shape as the offline frontend: the device is a dynamically allocated subclass of the target's own _MTLDevice that
// only adds this file's implementations; every other object is an own class answering the Metal protocol methods it implements.
// Every result comes from the runtime and the GPU: a refused call returns nil/NO with the runtime's reason, an encoder call the runtime
// refuses fails its command buffer (status Error, handlers run) instead of being dropped. A selector this frontend does not implement is
// reported through the missing-selector hook before the usual exception, so a hardware run names the gap.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <IOSurface/IOSurfaceRef.h>
#import <objc/runtime.h>
#import <objc/message.h>
#include "NativeRenderServer.h"
#include <os/log.h>
#include <algorithm>
#include <array>
#include <memory>
#include <deque>
#include <condition_variable>
#include <cmath>
#include <cstdarg>
#include <atomic>
#include <optional>
#include <mutex>
#include <set>
#include <pthread.h>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <sys/mman.h>
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <mach-o/dyld.h>
#include <mach-o/getsect.h>
#include <mach-o/loader.h>
#include <execinfo.h>
#include <mach/mach.h>
#include <malloc/malloc.h>
#include <thread>
#include <fcntl.h>
#include <unistd.h>
#include <sys/time.h>
#include <sys/sysctl.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <xpc/xpc.h>
#include "OopCompilerHelpers.h"
#include "AppCompatHelpers.h"
#include "CommandBufferContract.h"
#include <notify.h>
#include "SurfaceImportCache.h"
#include "bridge/NativeMetalObjects.h"
#include "SharedShaderCache.h"
#include "SandboxShaderCache.h"
#include "QueuePriority.h"
#include "RenderWorkerScheduling.h"
#include "NativeBridgeMetalFrontend.h"
#include "NativeGpuTrace.h"
#include "NativeGpuLatency.h"

extern "C" void sys_dcache_flush(void *start, size_t length);

static NmbDevice *gDevice;
static std::string gLoaderPath;   // the Turnip library the runtime loaded (its own handle is local to it)
static id gDeviceObject;
static bool (*gFrameTransport)(uint32_t,const void *,uint32_t);
static std::atomic<uint64_t> gFrameNumber{0};
// The kernel trace (gpu-trace=1) takes only the identities of the render, encode and completion threads, which the kernel's
// CPU sampler follows. Everything else of this process goes to the frame trace file.
static bool gpuTraceOn(){static const bool on=getenv("SHENG_GPU_TRACE")!=nullptr;return on;}
static void traceRuntimeWide(uint64_t,uint32_t,uint32_t);
static void frameRuntime(uint32_t event,uint64_t id,uint64_t a,uint64_t b){if(event==39 && a>=40 && native_gpu_latency_stage((uint32_t)a))traceRuntimeWide(id,(uint32_t)a,(uint32_t)b);}

// DEBUG (the guest's memory corruption, 2026-10-26): with NATIVE_METAL_ABORT_PROBE=1 in its environment, a process that aborts
// (a __stack_chk_fail among them) or faults (SIGSEGV, SIGBUS) first writes to its standard error whether the stack guard changed
// since this library loaded, the words around the guard, the thread's registers with, for each one that points at mapped
// memory, the first words there and how many of the 512 words of its 4 KiB page are zero (a page the kernel dropped reads all
// zero), and the thread's frames (fp, lr and the 12 words below each fp, where a frame keeps its copy of the guard).
extern "C" uintptr_t __stack_chk_guard;
static uintptr_t gGuardAtLoad;
static char *probeHex(char *at, uint64_t value) {
 for (int i = 15; i >= 0; --i) *at++ = "0123456789abcdef"[(value >> (i * 4)) & 0xf];
 return at;
}
static char *probeText(char *at, const char *text) {while (*text) *at++ = *text++; return at;}
extern "C" kern_return_t mach_vm_region(vm_map_read_t, mach_vm_address_t *, mach_vm_size_t *, vm_region_flavor_t, vm_region_info_t,
                                        mach_msg_type_number_t *, mach_port_t *);
// Whether [address, address + 4096) is mapped readable.
static bool probeReadable(uint64_t address) {
 mach_vm_address_t start = address & ~4095ull; mach_vm_size_t size = 0;
 vm_region_basic_info_data_64_t info; mach_msg_type_number_t count = VM_REGION_BASIC_INFO_COUNT_64; mach_port_t object = MACH_PORT_NULL;
 if (mach_vm_region(mach_task_self(), &start, &size, VM_REGION_BASIC_INFO_64, (vm_region_info_t)&info, &count, &object)) return false;
 return start <= (address & ~4095ull) && (address & ~4095ull) + 4096 <= start + size && (info.protection & VM_PROT_READ);
}
static void abortProbe(int signal, siginfo_t *si, void *context) {
 char line[512], *at = line;
 at = probeText(at, "native-metal abort probe: signal "); *at++ = char('0' + signal / 10); *at++ = char('0' + signal % 10);
 at = probeText(at, " address "); at = probeHex(at, (uint64_t)(uintptr_t)si->si_addr); *at++ = '\n';
 (void)!write(2, line, (size_t)(at - line)); at = line;
 const __darwin_arm_thread_state64 &ss = ((ucontext_t *)context)->uc_mcontext->__ss;
 for (int r = 0; r < 33; ++r) {
  const uint64_t value = r < 29 ? ss.__x[r] : r == 29 ? __darwin_arm_thread_state64_get_fp(ss) : r == 30 ? (uint64_t)(uintptr_t)__darwin_arm_thread_state64_get_lr_fptr(ss) : r == 31 ? __darwin_arm_thread_state64_get_sp(ss) : (uint64_t)(uintptr_t)__darwin_arm_thread_state64_get_pc_fptr(ss);
  at = line; at = probeText(at, "  r"); *at++ = char('0' + r / 10); *at++ = char('0' + r % 10); *at++ = ' ';
  at = probeHex(at, value & 0x0000ffffffffffffull);
  const uint64_t pointer = value & 0x0000ffffffffffffull;
  if (pointer >= 0x100000000ull && pointer < 0x1000000000ull && probeReadable(pointer)) {
   const volatile uint64_t *page = (const volatile uint64_t *)(pointer & ~4095ull);
   unsigned zero = 0;
   for (unsigned w = 0; w < 512; ++w) zero += !page[w];
   at = probeText(at, " zero words in its page ");
   *at++ = char('0' + zero / 100); *at++ = char('0' + zero / 10 % 10); *at++ = char('0' + zero % 10);
   at = probeText(at, ", at it:");
   const volatile uint64_t *word = (const volatile uint64_t *)(pointer & ~7ull);
   for (int i = 0; i < 4 && ((uint64_t)(uintptr_t)(word + i) & 4095) >= ((uint64_t)(uintptr_t)word & 4095); ++i) {*at++ = ' '; at = probeHex(at, word[i]);}
  }
  *at++ = '\n'; (void)!write(2, line, (size_t)(at - line));
 }
 at = line;
 at = probeText(at, "native-metal abort probe: stack guard now "); at = probeHex(at, __stack_chk_guard);
 at = probeText(at, ", at load "); at = probeHex(at, gGuardAtLoad); at = probeText(at, "; around it:");
 const volatile uintptr_t *guard = &__stack_chk_guard;
 for (int i = -4; i <= 4; ++i) {*at++ = ' '; at = probeHex(at, guard[i]);}
 *at++ = '\n'; (void)!write(2, line, (size_t)(at - line));
 uint64_t fp = __darwin_arm_thread_state64_get_fp(((ucontext_t *)context)->uc_mcontext->__ss);
 for (int frame = 0; frame < 8 && fp && !(fp & 7); ++frame) {
  if (!probeReadable(fp) || !probeReadable(fp - 96)) break;
  const volatile uint64_t *f = (const volatile uint64_t *)fp;
  at = line;
  at = probeText(at, "  frame "); *at++ = char('0' + frame);
  at = probeText(at, " fp "); at = probeHex(at, fp);
  at = probeText(at, " lr "); at = probeHex(at, f[1] & 0x0000ffffffffffffull);
  at = probeText(at, " below:");
  for (int i = 1; i <= 12; ++i) {*at++ = ' '; at = probeHex(at, f[-i]);}
  *at++ = '\n'; (void)!write(2, line, (size_t)(at - line));
  fp = f[0];
  if (!probeReadable(fp)) break;
 }
 if (signal != SIGABRT) {   // the fault happens again, unhandled: the crash report as before
  struct sigaction fallback = {}; fallback.sa_handler = SIG_DFL; sigaction(signal, &fallback, nullptr);
 }
}
// NATIVE_METAL_TIMING=1: the telemetry table (where the CPU side's time went: pipelines, libraries, compiles and the shader cache)
// written to standard error every 20 s (an app the system ends at the end of a test never reaches atexit).
extern "C" size_t native_bridge_metal_telemetry(char *out,size_t size);
static void *reportTiming(void *) {
 static char table[8192];   // the kernel's stderr-log=1 prints a write's first 8192 bytes
 for(;;) {
  sleep(20);
  const size_t length=native_bridge_metal_telemetry(table,sizeof table);
  const char *title="native-metal timing:\n";
  (void)!write(2,title,strlen(title));(void)!write(2,table,length);
 }
}
__attribute__((constructor)) static void installTimingReport() {
 if(!getenv("NATIVE_METAL_TIMING"))return;
 pthread_t thread;
 if(!pthread_create(&thread,nullptr,reportTiming,nullptr))pthread_detach(thread);
}
__attribute__((constructor)) static void installAbortProbe() {
 if (!getenv("NATIVE_METAL_ABORT_PROBE")) return;
 gGuardAtLoad = __stack_chk_guard;
 struct sigaction action = {};
 action.sa_sigaction = abortProbe; action.sa_flags = SA_SIGINFO;
 sigaction(SIGABRT, &action, nullptr); sigaction(SIGSEGV, &action, nullptr); sigaction(SIGBUS, &action, nullptr);
}
static uint64_t gRegistryID;
static NSString *gName;
static void (*gMissing)(const char *, const char *);

// What this device has been asked and refused, for the plugin's status line (native_bridge_metal_status): commits, render/compute pipelines made,
// refusals, and the last two refusals' texts. Counters only; nothing here changes a result.
static std::atomic<uint64_t> gCommits,gCommitFailures,gPipelines,gProblems,gCompleted,gWaitTimeouts;
static std::atomic<uint64_t> gTrimmedBlocks;   // kept empty memory blocks freed (watchIdleMemory, watchImportPressure)
// What the render server actually asks of the GPU (int-141: 59 commits in 200 s, and a desktop that behaves like CPU compositing): render passes,
// draws, the pixels of their first colour attachment, compute dispatches, blits and the largest pass (pixels).
static std::atomic<uint64_t> gPasses,gDraws,gPassPixels,gDispatches,gBlits,gBiggestPass,gFullScreenPasses;
// What the screen-size passes (2 Mpx and up) could draw on, for the SA row: how many ended, of them those whose draws' scissors reach
// 90 % of the target and those that drew nothing, and the pixels of the targets and of the scissors' bounding boxes. A bound from above:
// a draw may cover less than its scissor, and a pass that never sets one counts whole.
static std::atomic<uint64_t> gTileDispatches,gTilePipelines;   // tile dispatches encoded and tile pipeline states made (the SA row)
static std::atomic<uint64_t> gBigPassesEnded,gBigPassesWhole,gBigPassesEmpty,gBigPassTargetPixels,gBigPassScissorPixels;
// Where the time goes on the CPU side of the bridge: pipeline, library and function creation (count, total and slowest, in microseconds), and the
// last commits with what each held and how long the GPU took (commit to completion).
static uint64_t nowUs() {return clock_gettime_nsec_np(CLOCK_UPTIME_RAW)/1000;}
struct Timed {std::atomic<uint64_t> count{0},total{0},slowest{0};
 void add(uint64_t began){const uint64_t took=nowUs()-began;count++;total+=took;uint64_t seen=slowest.load();while(took>seen && !slowest.compare_exchange_weak(seen,took)){}}};
static Timed gTimePipeline,gTimeLibrary,gTimeFunction,gTimeEncodeToCommit;
// Where a frame's time goes, as histograms over power-of-two millisecond buckets (<1, <2, <4 ... <256, more): commit to completion of the
// command buffers that hold a full-screen pass (a frame's), of every other one, and a frame's encoding (creation to commit).
static std::atomic<uint64_t> gHistFrameGpu[10],gHistOtherGpu[10],gHistFrameEncode[10];
static void histAdd(std::atomic<uint64_t> *bins,uint64_t us) {unsigned b=0;const uint64_t ms=us/1000;while(b<9 && ms>=(1ull<<b))++b;bins[b]++;}
static Timed gTimeCompile;                     // the system compiler's requests (codeGenRequest), the shader cache's misses
static std::atomic<uint64_t> gCompileCached;   // requests the shader cache answered
static Timed gTimeWaitScheduled,gTimeWaitCompleted;
static Timed gTimeResourceWait;
static std::atomic<uint64_t> gResourceChecks,gResourceSkipped;
static Timed gTimeSurfaceFlush;
static std::atomic<uint64_t> gSurfaceFlushBytes,gSurfaceFlushDuplicates;
// The screen-size passes (2 Mpx or more) of a command buffer: how many, those whose draws' scissors reach 90 % of the target, and the
// last one over an IOSurface: the surface's id, its seed and whether it is in use (by the display) as the pass begins.
struct EncodedWork {uint32_t passes,draws,dispatches,blits;uint64_t pixels;uint16_t big,whole;uint32_t surface,seed;uint8_t inUse;};
struct CommitRecord {uint64_t committedUs=0,callbackUs=0,ageUs=0;int64_t scheduledUs=-1;uint32_t index=0;EncodedWork work={};};
static CommitRecord gCommitRing[32];
// Where the time between two render commits goes, by how long that interval was: [0] under 11 ms, [1] to 16.7, [2] to 33, [3] to 200 ms
// (longer ones are idle). pg = the earlier render buffer's commit-to-callback, enc = this buffer's creation-to-commit, res = what is left
// (negative when the two overlapped), kpx = the earlier one's thousands of pixels, hv = how many earlier ones were over 30 Mpx.
// ---- frame trace: one record per command buffer and per wait, appended to a file by a writer thread ----
// The file is read by the kernel's diagnostic export (BootDiagExport.c lists it), so a hang or a reset still leaves everything up to then.
// 72-byte records: type 1 command buffer {idx, t0 created, t1 committed, t2 scheduled (0: unknown), t3 completion callback, a passes, b draws,
// c thousands of pixels, d blits, tid creator thread, cpu0/cpu1 its cumulative CPU microseconds at creation and at commit, tid2 committing
// thread}; type 2 waitUntilCompleted {t0 begin, t1 end, tid, a caller (low 32 bits), cpu0 the thread's CPU time at the start, cpu1 at the end};
// type 3 the same for waitUntilScheduled; type 4 a thread's name {tid, 24 characters in t0..t2}; type 0 the file's first record {t0 nowUs() now, t1 wall clock microseconds, b process id, c wall clock
// seconds, d format version 2}; type 7 a render pass from Turnip's ring (tu_pass_ring_read) {t0 recorded, t1 its sequence, a width | height << 16, b mode (0 GMEM, 1 SYSMEM
// by the autotuner, 2 SYSMEM otherwise) | colour attachments << 8 | flags (1 mutable view, 2 linear, 4 unpadded, 8 loaded, 16 stored, 32 FDM) << 16 | the first colour
// attachment's view swap << 24, c draws | VkFormat << 16, d thousands of pixels, t2/t3 when the GPU began and ended it in microseconds of its always-on counter (0: not
// run when read; read 300 ms after it was recorded)}; type 8 a kernel submission from the Turnip kmd's ring (tu_darwin_submit_ring_read) {t0 when
// it began, t1 its sequence, a the kernel fence, b microseconds waiting for an unsubmitted sync, c microseconds in the kernel calls, d of those waiting for ring space,
// cpu0 busy answers | chunks << 16 | indirect buffers << 24}; type 12 a runtime command buffer stage (nmb_stage_ring_read, bridge patch 0022) {t0 when (us of the
// uptime clock), t1 the command buffer's id (its shared state's address; 0 the scheduler thread), a stage, b arg, c sequence}. Times are nowUs().
struct TraceRec {uint32_t type,idx;uint64_t t0,t1,t2,t3;uint32_t a,b,c,d,tid,cpu0,cpu1,tid2;};
static_assert(sizeof(TraceRec)==72,"trace record");
static TraceRec gTrace[16384];
static std::atomic<uint32_t> gTraceHead{0};
static std::atomic<bool> gTraceStarted{false};
// What this process's queues asked for with setGPUPriority:/setBackgroundGPUPriority: and how many of those reached the driver.
static std::atomic<uint32_t> gAskFg{0xffffffffu},gAskBg{0xffffffffu},gAskCount{0},gAskSent{0};
static bool nbForwardPriority(uint32_t foreground,uint32_t background);
static NBQueuePriorities gQueuePriorities;
static std::mutex gPriorityLock;
// Every diagnostic of this process (the frame trace, the sampler, Turnip's pass stamps and submission ring, the runtime's stage ring) runs only
// with SHENG_DIAG set, which the plugin sets from the boot argument diag=1 before the device opens (NativeAdrenoMetalPlugin.mm).
static bool diagOn() {static const bool on=getenv("SHENG_DIAG")!=nullptr;return on;}
static uint32_t threadCpuUs() {
 thread_basic_info_data_t info;mach_msg_type_number_t count=THREAD_BASIC_INFO_COUNT;
 if(thread_info(pthread_mach_thread_np(pthread_self()),THREAD_BASIC_INFO,(thread_info_t)&info,&count)!=KERN_SUCCESS)return 0;
 return (uint32_t)((uint64_t)(info.user_time.seconds+info.system_time.seconds)*1000000ull+(uint64_t)(info.user_time.microseconds+info.system_time.microseconds));
}
static uint32_t threadIdLow() {uint64_t id=0;pthread_threadid_np(NULL,&id);return (uint32_t)id;}
static bool traceWanted() {static const bool on=diagOn() && nativeIsRenderServer();return on;}
static void traceCommandThread(uint32_t &cpu,uint32_t &tid) {
 if(traceWanted()){cpu=threadCpuUs();tid=threadIdLow();}
}
static void tracePush(const TraceRec &rec) {
 if(!traceWanted())return;
 if(rec.type==12 && (rec.a>=40 || !native_gpu_latency_stage(rec.a)))return;
 if(rec.type==9 || rec.type==10 || rec.type==11)return;
 const uint32_t at=gTraceHead.fetch_add(1);
 gTrace[at%16384]=rec;
 gTrace[at%16384].idx=rec.type==1?rec.idx:at;
}
// The runtime's compact stage ring has a 16-bit argument. Keep memory sizes and
// handle halves directly from its full-width diagnostic hook in the file.
static void traceRuntimeWide(uint64_t id,uint32_t stage,uint32_t argument) {
 TraceRec rec{};rec.type=22;rec.t0=nowUs();rec.t1=id;rec.a=stage;rec.b=argument;tracePush(rec);
}
static thread_local uint64_t tEncodeBatchId;
static void traceThread(uint32_t role) {
 if(!diagOn() || !gpuTraceOn() || !gFrameTransport)return;
 uint64_t tid=0;pthread_threadid_np(nullptr,&tid);
 static std::atomic<uint64_t> seen[128];const uint64_t key=(tid<<2)|role;
 for(auto &slot:seen) {
  uint64_t value=slot.load();if(value==key)return;
  if(!value && slot.compare_exchange_strong(value,key)) {
   NativeGpuTraceRecord rec{};rec.event=GpuTraceThread;rec.value[0]=tid;rec.value[1]=role;
   pthread_getname_np(pthread_self(),(char *)&rec.value[2],32);(void)gFrameTransport(NativeGpuTraceMethod,&rec,sizeof(rec));return;
  }
 }
}
// Types 14/15 persist CPU-side phases beside runtime stages in frames.trace.
// Gate at the call site: the commit index and surface count are Objective-C messages.
#define FRONT_STAGE(...) do { if(traceWanted())recordFrontStage(__VA_ARGS__); } while(0)
static void recordFrontStage(uint64_t command,uint64_t commit,uint32_t phase,uint64_t bytes=0,uint32_t surfaces=0) {
 uint64_t tid=0;pthread_threadid_np(nullptr,&tid);
 TraceRec rec={};rec.type=15;rec.t0=nowUs();rec.t1=command;rec.t2=commit;rec.t3=tEncodeBatchId;
 rec.a=phase;rec.b=(uint32_t)tid;rec.c=surfaces;rec.d=(uint32_t)(bytes>>10);tracePush(rec);
}
// d: at a batch's end (phase 3), the CPU time the encoding thread spent in it, in us (the rest of its run was waiting).
static void batchStage(uint64_t batch,uint32_t phase,uint64_t queuedUs,uint32_t tasks,uint32_t depth,uint32_t cpuUs=0) {
 if(!traceWanted())return;
 TraceRec rec={};rec.type=14;rec.t0=nowUs();rec.t1=batch;rec.t2=queuedUs;rec.a=phase;rec.b=tasks;rec.c=depth;rec.d=cpuUs;rec.tid=threadIdLow();tracePush(rec);
}
static thread_local uint64_t tDetailCommand;
static std::atomic<uint64_t> gDetailSequence{0};
static uint64_t blockInvoke(id block) {
 if(!traceWanted() || !block)return 0;
 uintptr_t function=0;memcpy(&function,(const char *)(__bridge const void *)block+16,sizeof function);return function;
}
static void detailDefinition(uint64_t key,const char *label) {
 static std::atomic<uint64_t> seen[1024];
 if(!key || !label)return;
 for(auto &slot:seen) {
  uint64_t old=slot.load(std::memory_order_relaxed);if(old==key)return;
  if(!old && slot.compare_exchange_strong(old,key)) {
   char text[64]={};strncpy(text,label,sizeof text-1);
   for(unsigned part=0;part<2;++part) {
    uint64_t words[4]={};memcpy(words,text+part*32,32);
    TraceRec rec{};rec.type=19;rec.t0=key;rec.a=part;memcpy(&rec.t1,words,24);memcpy(&rec.b,(char *)words+24,8);tracePush(rec);
   }
   return;
  }
 }
}
static void detailPoint(uint64_t id,uint32_t kind,uint32_t phase,uint64_t command,uint64_t object,uint64_t function,
                        uint64_t began,uint64_t parent,uint64_t queued,uint32_t line=0,uint64_t ended=0) {
 const uint64_t now=ended?ended:nowUs();
 uint64_t tid=0;pthread_threadid_np(nullptr,&tid);
 TraceRec rec{};rec.type=17;rec.t0=now;rec.t1=id;rec.t2=command;rec.t3=object;
 rec.a=kind|(phase<<16);rec.b=(uint32_t)tid;rec.c=(uint32_t)function;rec.d=(uint32_t)(function>>32);
 rec.cpu0=(uint32_t)(began?now-began:0);rec.cpu1=line;tracePush(rec);
 if(phase!=1) {
  TraceRec link{};link.type=18;link.t0=now;link.t1=id;link.t2=parent;link.t3=queued;
  link.a=(uint32_t)began;link.b=(uint32_t)(began>>32);tracePush(link);
 }
}
struct DetailCommandScope {
 uint64_t previous;
 explicit DetailCommandScope(uint64_t command):previous(tDetailCommand){tDetailCommand=command;}
 ~DetailCommandScope(){tDetailCommand=previous;}
};
struct DetailSpan {
 uint64_t id=0,began=0,command=0,object=0,function=0,parent=0;uint32_t kind=0;bool announced=false;
 DetailSpan(uint32_t k,uint64_t o,uint64_t f=0,bool announce=false):object(o),function(f),kind(k),announced(announce) {
  if(!traceWanted())return;
  id=++gDetailSequence;began=nowUs();command=tDetailCommand;
  if(announce){detailPoint(id,kind,1,command,object,function,0,parent,0);began=nowUs();}
 }
 ~DetailSpan(){if(id){uint64_t end=nowUs();if(announced || end-began>=250)detailPoint(id,kind,2,command,object,function,began,parent,0,0,end);}}
};
static uint64_t encodeCommandOf(id);
static void traceStartWriter();
// type 5 swap served by the scanout client: {idx, t0 offer arrived, t1 GPU copy returned, t2 swap completed, a sequence, b result}
extern "C" void NBTraceSwap(uint64_t offered,uint64_t copied,uint64_t completed,uint32_t sequence,uint32_t result) {
 TraceRec rec={};rec.type=5;rec.t0=offered;rec.t1=copied;rec.t2=completed;rec.a=sequence;rec.b=result;tracePush(rec);
 traceStartWriter();
}
static void traceNote(uint32_t tid) {
 static std::atomic<uint32_t> seen[64];
 for(unsigned i=0;i<64;i++){uint32_t v=seen[i].load();if(v==tid)return;if(!v){uint32_t zero=0;if(seen[i].compare_exchange_strong(zero,tid))break;if(seen[i].load()==tid)return;}}
 TraceRec rec={};rec.type=4;rec.tid=tid;pthread_getname_np(pthread_self(),(char *)&rec.t0,24);tracePush(rec);
}

// The runtime loads Turnip after this process may have started; its handle is local to it, so the exported setter is found by the path.
static bool nbForwardPriority(uint32_t foreground,uint32_t background) {
 typedef bool (*SetPriority)(uint32_t,uint32_t);
 static std::atomic<SetPriority> setter{nullptr};
 SetPriority fn=setter.load();
 if(!fn) {
  if(gLoaderPath.empty())return false;
  void *turnip=dlopen(gLoaderPath.c_str(),RTLD_NOW|RTLD_NOLOAD);
  if(!turnip)return false;
  fn=(SetPriority)dlsym(turnip,"tu_darwin_set_priority");
  dlclose(turnip);
  if(!fn)return false;
  setter.store(fn);
 }
 gAskCount.fetch_add(1);
 if(!fn(foreground,background))return false;
 gAskSent.fetch_add(1);gAskFg.store(foreground);gAskBg.store(background);return true;
}
static void traceStartWriter() {
 // The file is the render server's: SpringBoard, which runs as the same user, opened the same path with O_TRUNC and the two processes'
 // records overwrote each other's at their own offsets (untagged-3f2bd680: SpringBoard's header, two interleaved stage sequences).
 // Only the render server writes the file; no other process reads its Turnip rings.
 static const bool render=nativeIsRenderServer();
 if(!diagOn() || !render)return;
 bool expected=false;
 if(!gTraceStarted.compare_exchange_strong(expected,true))return;
 std::thread([]{
  pthread_setname_np("frame-trace");
  int fd=-1;
  // The render server's trace file: backboardd's cache on iPadOS; on macOS a directory of its own under /private/var/tmp, which
  // WindowServer may write (its shader cache lies beside it).
  static const char *const paths[]={"/private/var/mobile/Library/Caches/com.apple.backboardd/m2v/frames.trace","/private/var/root/Library/Caches/com.apple.backboardd/m2v/frames.trace",
   "/private/var/tmp/NativeAdrenoMetal.trace/frames.trace"};
  mkdir("/private/var/tmp/NativeAdrenoMetal.trace",0755);
  uint32_t written=0;
  struct PassRec {uint64_t ns;uint32_t seq;uint16_t width,height;uint8_t mode,colors,flags,swap;uint16_t draws,format;uint32_t kpx;uint64_t gpuBegin,gpuEnd;uint16_t fsInstrs,fsTex,fsSy,fsSs;int8_t fsWaves,fsRegs;uint8_t samples,ds;uint32_t bandwidth,verts,fsHash;};
  struct SubRec {uint64_t ns;uint32_t seq,fence,syncWaitUs,callUs,spaceWaitUs;uint16_t busy;uint8_t chunks,buffers;};
  static_assert(sizeof(PassRec)==72 && sizeof(SubRec)==32,"turnip ring records");
  uint32_t passFrom=0,subFrom=0;
  void *turnip=nullptr;
  uint32_t (*passRead)(uint32_t,PassRec *,uint32_t,uint32_t *)=nullptr;
  uint32_t (*subRead)(uint32_t,SubRec *,uint32_t,uint32_t *)=nullptr;
  void (*copyStats)(uint64_t *)=nullptr;
  uint64_t copyLast[16]={};
  bool header=false;
  for(;;) {
   usleep(250000);
   if(render && fd<0)for(const char *path:paths){fd=open(path,O_WRONLY|O_CREAT|O_TRUNC,0644);if(fd>=0)break;}
   if(render && fd<0)continue;
   if(!turnip && !gLoaderPath.empty()) {   // the runtime loads Turnip after this thread may have started
    turnip=dlopen(gLoaderPath.c_str(),RTLD_NOW|RTLD_NOLOAD);
    if(turnip) {
     passRead=(uint32_t (*)(uint32_t,PassRec *,uint32_t,uint32_t *))dlsym(turnip,"tu_pass_ring_read");
     subRead=(uint32_t (*)(uint32_t,SubRec *,uint32_t,uint32_t *))dlsym(turnip,"tu_darwin_submit_ring_read");
     copyStats=(void (*)(uint64_t *))dlsym(turnip,"tu_copy_row_stats");
    }
   }
   if(render && !header) {
    header=true;
    struct timeval wall;gettimeofday(&wall,nullptr);
    TraceRec rec={};rec.type=0;rec.t0=nowUs();rec.t1=(uint64_t)wall.tv_sec*1000000ull+(uint64_t)wall.tv_usec;rec.b=(uint32_t)getpid();rec.c=(uint32_t)wall.tv_sec;rec.d=2;tracePush(rec);
   }
   // Turnip's own rings (render passes, kernel submissions) go into the same file, in the order they are read.
   if(passRead) {
    PassRec recs[64];uint32_t newest=0;
    for(;;) {
     const uint32_t n=passRead(passFrom,recs,64,&newest);
     // A pass recorded in the last 300 ms may not have run yet: it is read, with its GPU times, at the next turn.
     const uint64_t ripe=nowUs()-300000;
     uint32_t taken=0;
     for(uint32_t i=0;i<n && recs[i].ns/1000<=ripe;i++,taken++) {
      const PassRec &p=recs[i];
      TraceRec rec={};rec.type=7;rec.t0=p.ns/1000;rec.t1=p.seq;rec.a=p.width|(uint32_t)p.height<<16;
      rec.b=p.mode|(uint32_t)p.colors<<8|(uint32_t)p.flags<<16|(uint32_t)p.swap<<24;rec.c=p.draws|(uint32_t)p.format<<16;rec.d=p.kpx;
      rec.t2=p.gpuBegin/1000;rec.t3=p.gpuEnd/1000;
      if(render) {
       tracePush(rec);
       // type 13, the pass's shader and geometry figures (read with type 7 by seq): a = instructions | texture fetches << 16, b = (sy) | (ss) stalls << 16,
       // c = waves | GPR << 8 | samples << 16 | depth/stencil << 24, d = bandwidth per sample, tid = vertices
       TraceRec detail={};detail.type=13;detail.t0=p.ns/1000;detail.t1=p.seq;
       detail.a=p.fsInstrs|(uint32_t)p.fsTex<<16;detail.b=p.fsSy|(uint32_t)p.fsSs<<16;
       detail.c=(uint8_t)p.fsWaves|(uint32_t)(uint8_t)p.fsRegs<<8|(uint32_t)p.samples<<16|(uint32_t)p.ds<<24;
       detail.d=p.bandwidth;detail.tid=p.verts;
       detail.cpu0=p.fsHash;   // the heaviest fragment shader's tu_hash32, joined to the pipeline log's names
       tracePush(detail);
      }
      passFrom=p.seq+1;
     }
     if(n<64 || taken<n)break;
    }
   }
   if(!render)continue;   // the submissions, stages and file are the render server's
   if(subRead) {
    SubRec recs[64];uint32_t newest=0;
    for(;;) {
     const uint32_t n=subRead(subFrom,recs,64,&newest);
     for(uint32_t i=0;i<n;i++) {
      const SubRec &p=recs[i];
      TraceRec rec={};rec.type=8;rec.t0=p.ns/1000;rec.t1=p.seq;rec.a=p.fence;rec.b=p.syncWaitUs;rec.c=p.callUs;rec.d=p.spaceWaitUs;
      rec.cpu0=p.busy|(uint32_t)p.chunks<<16|(uint32_t)p.buffers<<24;
      tracePush(rec);subFrom=p.seq+1;
     }
     if(n<64)break;
    }
   }
   {
    struct StageRec {uint64_t ns,id;uint32_t seq;uint16_t stage,arg;};
    static_assert(sizeof(StageRec)==24,"stage record");
    static uint64_t stageFrom=0;
    StageRec recs[256];
    for(;;) {
     uint64_t next=stageFrom;
     const size_t n=nmb_stage_ring_read(stageFrom,recs,256,&next);
     for(size_t i=0;i<n;i++) {
      TraceRec rec={};rec.type=12;rec.t0=recs[i].ns/1000;rec.t1=recs[i].id;rec.a=recs[i].stage;rec.b=recs[i].arg;rec.c=recs[i].seq;
      tracePush(rec);
     }
     stageFrom=next;
     if(n<256)break;
    }
   }
   if(copyStats) {
    uint64_t now[16]={};copyStats(now);
    if(memcmp(now,copyLast,sizeof now)) {
     memcpy(copyLast,now,sizeof now);
     TraceRec rec={};rec.type=11;rec.t0=nowUs();rec.t1=now[0]|now[3]<<32;rec.t2=now[1]|now[4]<<32;rec.t3=now[2];
     rec.a=(uint32_t)now[5];rec.b=(uint32_t)now[6];rec.c=(uint32_t)now[7];rec.d=(uint32_t)now[9];rec.tid=(uint32_t)now[8];rec.cpu0=(uint32_t)(now[8]>>32);
     tracePush(rec);
    }
   }
   uint32_t head=gTraceHead.load();
   if(head<written+4)continue;
   head-=4;                                   // records still being filled stay for the next round
   if(head-written>16000)written=head-16000;   // the ring lapped the writer: the oldest are gone
   // The file stops growing at kFramesTraceCap (64 MiB): it stays within half of the diagnostic export region, and Data never
   // holds more than that of it. Later records are dropped.
   static constexpr uint64_t kFramesTraceCap=64ull<<20;
   static uint64_t fileBytes=0;
   while(written<head){
    uint32_t n=head-written;const uint32_t room=16384-written%16384;if(n>room)n=room;
    const uint64_t left=(kFramesTraceCap-fileBytes)/sizeof(TraceRec);
    if(!left){written=head;break;}
    if(n>left)n=(uint32_t)left;
    if(write(fd,&gTrace[written%16384],n*sizeof(TraceRec))<0)break;
    written+=n;fileBytes+=n*sizeof(TraceRec);
   }
   // A test boot ends in a reset, not a shutdown: what was written reaches the disk every two seconds at the latest.
   static uint64_t syncedBytes=0;static uint32_t turns=0;
   if(++turns%8==0 && syncedBytes!=fileBytes){fsync(fd);syncedBytes=fileBytes;}
  }
 }).detach();
}

struct FrameAttribution {
 uint64_t prevCommitUs=0,prevCtcUs=0,prevKpx=0;
 struct Bin {uint32_t n=0,heavy=0;uint64_t sumI=0,sumPg=0,sumEnc=0,sumKpx=0;int64_t sumRes=0;} bins[4];
};
static FrameAttribution gAttribution;
// Who calls waitUntilCompleted: the caller's return address (the 36 low bits) and its caller's, with a count and the total wait.
struct WaitCaller {std::atomic<uint64_t> lr{0},lr2{0};std::atomic<uint32_t> n{0};std::atomic<uint64_t> us{0};char thread[24]={0},symbol[28]={0};};
static WaitCaller gWaitCallers[8];
static void noteWaitCaller(uint64_t lr,uint64_t lr2,uint64_t us) {
 for(unsigned i=0;i<8;i++) {
  uint64_t seen=gWaitCallers[i].lr.load();
  if(!seen){uint64_t zero=0;if(gWaitCallers[i].lr.compare_exchange_strong(zero,lr)){
   gWaitCallers[i].lr2=lr2;pthread_getname_np(pthread_self(),gWaitCallers[i].thread,sizeof gWaitCallers[i].thread);
   Dl_info info;if(dladdr((void*)(uintptr_t)lr2,&info)&&info.dli_sname)strlcpy(gWaitCallers[i].symbol,info.dli_sname,sizeof gWaitCallers[i].symbol);
  }seen=gWaitCallers[i].lr.load();}
  if(seen==lr){gWaitCallers[i].n++;gWaitCallers[i].us+=us;return;}
 }
}
static std::mutex &gCommitLock=*new std::mutex;   // never destroyed (see gAskedLock)
// Command buffers committed in the last windowUs microseconds (at most the ring's 32): shader priming waits while the render server animates.
extern "C" unsigned native_bridge_metal_recent_commits(uint64_t windowUs) {
 const uint64_t now=nowUs();unsigned n=0;
 std::lock_guard<std::mutex> lock(gCommitLock);
 for(const CommitRecord &r: gCommitRing)if(r.index && r.committedUs<=now && now-r.committedUs<=windowUs)n++;
 return n;
}
static std::mutex &gProblemLock=*new std::mutex;   // never destroyed (see gAskedLock)
static char gLastProblems[2][200];
// The process's first problem, kept: a client process has no telemetry table, and its first refusal is usually the cause of the rest.
static char gFirstProblem[200];
// Called once with the first problem, on the thread that hit it: a polling reader missed WidgetRenderer's, which crashed within its first second.
void (*native_bridge_metal_problem_hook)(const char *);
// Shader priming's thread: its refusals (a vertex function primed without the vertex descriptor its app gives it) are counted, not
// reported, so the first problem and the last ones stay the clients' own.
// Process-local evidence in a diagnostic boot, carried in the existing kernel text channel.
// Only the selected client emits these notifications. They do not schedule GPU work.
static bool iconMetalTrace() {
 return gpuTraceOn() && gFrameTransport && !strcmp(getprogname(), "iconservicesagent");
}
static void iconMetalText(const char *line) {
 NativeGpuTraceRecord rec{};
 rec.event=GpuTraceProblem;
 strlcpy((char *)&rec.value[1],line,sizeof(rec.value)-sizeof(rec.value[0]));
 (void)gFrameTransport(NativeGpuTraceMethod,&rec,sizeof(rec));
}
static thread_local bool tQuietProblems;
extern "C" void native_bridge_metal_quiet_problems(bool quiet) {tQuietProblems=quiet;}
// Notes every process makes and that change nothing it draws: they must not stand in the one line a client's failure is reported on.
static bool harmlessProblem(NSString *what) {
 for(NSString *prefix in @[@"native-metal: no device answer",@"native-metal: setGPUPriority",@"native-metal: setBackgroundGPUPriority",
                           @"native-metal: binary archive refused",@"native-metal: texture layouts are"])
  if([what hasPrefix:prefix])return true;
 return false;
}
static void noteProblem(NSString *what) {
 gProblems++;
 if(tQuietProblems)return;
 std::lock_guard<std::mutex> lock(gProblemLock);
 // The client's line shows its latest real problem (a later failure is what ends a process; the first one was often a harmless note).
 if(!harmlessProblem(what)) {
  char line[sizeof gFirstProblem];
  strlcpy(line,what.UTF8String?:"?",sizeof line);
  if(strcmp(line,gFirstProblem)) {
   memcpy(gFirstProblem,line,sizeof line);
   if(native_bridge_metal_problem_hook)native_bridge_metal_problem_hook(gFirstProblem);
  }
 }
 // With gpu-trace=1 each distinct refusal text reaches the kernel GPU ring (event 65, 88 characters a part), for the processes
 // whose crash follows a nil Metal object (iconservicesagent in untagged-102cb4a069).
 if(gpuTraceOn() && gFrameTransport) {
  const char *text=what.UTF8String?:"?";const size_t length=strlen(text);
  for(uint64_t part=0;part<2 && part*88<length;++part) {
   NativeGpuTraceRecord rec{};rec.event=GpuTraceProblem;rec.value[0]=part;
   strncpy((char *)&rec.value[1],text+part*88,88);(void)gFrameTransport(NativeGpuTraceMethod,&rec,sizeof(rec));
  }
 }
 memcpy(gLastProblems[1],gLastProblems[0],sizeof gLastProblems[0]);
 strlcpy(gLastProblems[0],what.UTF8String?:"?",sizeof gLastProblems[0]);
}
// A note from the plugin (NativeAdrenoMetalPlugin.mm), for the telemetry's problem lines.
extern "C" void native_bridge_metal_note(const char *what) {noteProblem([NSString stringWithUTF8String:what]?:@"?");}
// NMB_LOG_STDERR / native_bridge_metal_set_log_stderr: also echo problem notes on stderr (stderr-log=1).
static std::atomic<int> gLogStderrSaid{-1};
extern "C" void native_bridge_metal_set_log_stderr(bool on) {gLogStderrSaid.store(on?1:0,std::memory_order_relaxed);}
static bool logToStderr() {
 const int said=gLogStderrSaid.load(std::memory_order_relaxed);
 if(said>=0)return said!=0;
 static const bool on=getenv("NMB_LOG_STDERR")!=nullptr;
 return on;
}
// The GPU stack's log lines (log-gpu=1 on the boot line: the plugin sets SHENG_LOG_GPU): the log output, the pipeline journal. The problem notes that feed
// the status rows (noteProblem) are kept either way. A line goes to the system log as a public string: NSLog's object arguments are
// stored redacted on macOS 27 (every line of a refusal's text read "<private>" in the log archive).
static bool logGpuOn() {static const bool on=getenv("SHENG_LOG_GPU")!=nullptr;return on;}
#define GLOG(...) do{if(logGpuOn()){NSString *glogText=[NSString stringWithFormat:__VA_ARGS__];\
 os_log(OS_LOG_DEFAULT,"%{public}s",glogText.UTF8String?:"?");}}while(0)
// NBLOG lines (refusals and other problems, rare) stay in the unified log whatever log-gpu says, and public: NSLog(@"%@") stored
// every line as <private>, so a refusal's reason was unreadable in a log archive.
// UniXNU-piano (tooling/metal/turnip-a830/frontend): on stderr, which the kernel's stderr-log=1 puts on the console, each call site
// writes its first 8 lines and then its 16th, 32nd, 64th, ... with the count: a refusal a client repeats every frame (a feature it
// uses and this device has not got) stays visible without flooding the console. The unified log and the problem notes get every one.
#define NBLOG(...) do{NSString *nbText=[NSString stringWithFormat:__VA_ARGS__];os_log(OS_LOG_DEFAULT,"%{public}s",nbText.UTF8String?:"?");\
 noteProblem(nbText);\
 if(logToStderr()){static std::atomic<uint32_t> nbSiteLines{0};const uint32_t nbLine=++nbSiteLines;\
  if(nbLine<=8)fprintf(stderr,"%s: %.140s\n",getprogname(),nbText.UTF8String?:"?");\
  else if(!(nbLine&(nbLine-1)))fprintf(stderr,"%s: [#%u] %.130s\n",getprogname(),nbLine,nbText.UTF8String?:"?");}}while(0)
// The render server does not get past the loss of its GPU context: CoreAnimation keeps submitting to the dead context and
// the display shows the surfaces it composed last until backboardd restarts (the hang's evidence is in the host's KGSL log
// and the context's loss mask, not here). End it once its completed handlers have seen the error; launchd starts it
// again, SpringBoard with it, and the screen comes back at the lock screen. Other clients get AccessRevoked and decide.
// Whether this process is the system's compositor: the host says so (native_bridge_metal_set_render_server, from its server path
// -- the iPadOS plugin's for backboardd, a macOS one's for WindowServer); until it does, the iPadOS render server's name.
static std::atomic<int> gRenderServerSaid{-1};
extern "C" void native_bridge_metal_set_render_server(bool on) {gRenderServerSaid=on?1:0;}
static bool isRenderServer() {
 const int said=gRenderServerSaid.load();
 if(said>=0)return said;
 return nativeIsRenderServer();
}
// macOS (Droid-VM/macOS-DroidVM's plugin changes, folded in here): its compositor's surface textures are counted in use per command
// buffer, not for their life; XR10 is hidden from WindowServer alone; big 4:2:0 textures are read in place or refused. iPadOS keeps
// its own behaviour in each of those.
#if TARGET_OS_OSX
static constexpr bool kMacOS=true;
#else
static constexpr bool kMacOS=false;
#endif
// METAL2VULKAN_YCBCR_PLANES_ONLY / native_bridge_metal_set_ycbcr_planes_only: read 4:2:0 surface textures over their planes in place.
static std::atomic<int> gYcbcrPlanesOnlySaid{-1};
extern "C" void native_bridge_metal_set_ycbcr_planes_only(bool on) {gYcbcrPlanesOnlySaid.store(on?1:0,std::memory_order_relaxed);}
static bool ycbcrPlanesInPlace() {
 const int said=gYcbcrPlanesOnlySaid.load(std::memory_order_relaxed);
 if(said>=0)return said!=0;
 static const bool on=getenv("METAL2VULKAN_YCBCR_PLANES_ONLY")!=nullptr;
 return on;
}
static void endRenderServerAfterGpuLoss() {
 static std::atomic<bool> ending{false};
 if(!isRenderServer() || ending.exchange(true))return;
 NBLOG(@"native-metal: the render server's GPU context is lost; ending %s so launchd starts it again",NATIVE_RENDER_SERVER);
 dispatch_after(dispatch_time(DISPATCH_TIME_NOW,(int64_t)(500*NSEC_PER_MSEC)),dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE,0),^{
  kill(getpid(),SIGTERM);
 });
}
// The pixel formats textures were asked for (first eight distinct), with how many were refused: native_bridge_metal_formats.
static uint32_t gFormats[8];static unsigned gFormatCount;static std::atomic<uint64_t> gTextureRefusals;
// Textures over IOSurfaces: made, refused, and how many of the requests named a planar surface.
static std::atomic<uint64_t> gSurfaceTextures,gSurfaceRefusals,gSurfacePlanar,gSurfaceB3a8;
static std::atomic<uint64_t> gSurfaceRotations[5];
static uint64_t textureRotation(id descriptor) {
 SEL sel=sel_registerName("rotation");
 return [descriptor respondsToSelector:sel]?((NSUInteger (*)(id,SEL))objc_msgSend)(descriptor,sel):0;
}
static bool textureFlag(id descriptor,const char *name) {
 SEL sel=sel_registerName(name);
 return [descriptor respondsToSelector:sel] && ((BOOL (*)(id,SEL))objc_msgSend)(descriptor,sel);
}
// Diagnostic, render server only, while /private/var/ngpu/debug/texture-log exists when it starts: every texture made over an
// IOSurface or a no-copy buffer is logged "native-metal: texture-log ..." with the surface's own size, rows, format and planes
// next to the texture's, to tell which memory and which shape a garbled layer was drawn from.
static const bool gLogTextures=isRenderServer() && access("/private/var/ngpu/debug/texture-log",F_OK)==0;
static std::atomic<uint64_t> gTexturesLogged;
// The first 2000 texture-log lines, then every 100th: the uploads run every frame.
static bool textureLogTurn() {const uint64_t n=++gTexturesLogged;return n<=2000 || n%100==0;}
static void logTexture(const char *kind,MTLTextureDescriptor *d,IOSurfaceRef surface,NSUInteger plane,const void *bytes,
                       NSUInteger offset,NSUInteger row,bool made) {
 if(!textureLogTurn())return;
 const uint64_t n=gTexturesLogged.load();
 if(surface)
  GLOG(@"native-metal: texture-log %llu %s %s desc %lux%lu fmt %lu rot %lu | surface id %u %zux%zu rows %zu fmt %08x planes %zu "
        @"plane %lu alloc %zu | offset %lu rows %lu",(unsigned long long)n,kind,made?"made":"REFUSED",(unsigned long)d.width,
        (unsigned long)d.height,(unsigned long)d.pixelFormat,(unsigned long)textureRotation(d),IOSurfaceGetID(surface),
        IOSurfaceGetWidth(surface),IOSurfaceGetHeight(surface),IOSurfaceGetBytesPerRow(surface),IOSurfaceGetPixelFormat(surface),
        IOSurfaceGetPlaneCount(surface),(unsigned long)plane,IOSurfaceGetAllocSize(surface),(unsigned long)offset,(unsigned long)row);
 else
  GLOG(@"native-metal: texture-log %llu %s %s desc %lux%lu fmt %lu | memory %p offset %lu rows %lu",(unsigned long long)n,kind,
        made?"made":"REFUSED",(unsigned long)d.width,(unsigned long)d.height,(unsigned long)d.pixelFormat,bytes,(unsigned long)offset,
        (unsigned long)row);
}
// The last refused surface texture: the check that refused it (1 plane, 2 base, 3 plane range, 4 import, 5 texture), the surface's format,
// planes, requested plane, plane offset, plane row bytes and allocation, and the descriptor's size and pixel format.
struct SurfaceRefusal {uint32_t step,format,planes,plane,pixelFormat;uint64_t offset,row,allocation,width,height,surfaceWidth,surfaceHeight,rotation;bool framebufferOnly;};
static SurfaceRefusal gSurfaceLastRefusal;
#if !TARGET_OS_OSX
// Shader priming's progress (PrimeShaders.h, in the plugin), for the PR row. Weak here: the plugin's own definition wins, and a host
// binary that links the frontend without the plugin (every check-*-host.py test) has zeroes instead of an undefined symbol.
extern "C" {
__attribute__((weak)) volatile uint32_t native_prime_compiling;
__attribute__((weak)) volatile uint32_t native_prime_libraries_done;
__attribute__((weak)) volatile uint32_t native_prime_libraries_total;
__attribute__((weak)) volatile uint32_t native_prime_made;
__attribute__((weak)) volatile uint32_t native_prime_rate;
__attribute__((weak)) volatile uint32_t native_prime_functions_resumed;
__attribute__((weak)) volatile uint32_t native_prime_libraries_primed;   // libraries this process's passes compiled
__attribute__((weak)) volatile uint32_t native_prime_libraries_skipped;  // other GPUs' driver bundles (whole system) or not loaded here
__attribute__((weak)) volatile uint32_t native_prime_pass_complete;
__attribute__((weak)) volatile uint32_t native_prime_libraries_failed;
__attribute__((weak)) volatile uint32_t native_prime_functions_refused;
__attribute__((weak)) volatile uint32_t native_prime_functions_skipped;
__attribute__((weak)) volatile uint32_t native_prime_inventory_failed;
__attribute__((weak)) volatile uint32_t native_prime_scope;              // 0 no pass yet, 1 loaded bundles only, 2 the whole system
}
#endif
static void refuseSurface(uint32_t step,IOSurfaceRef surface,MTLTextureDescriptor *d,NSUInteger plane,uint64_t offset,uint64_t row) {
 gSurfaceRefusals++;
 SurfaceRefusal r={step,surface?IOSurfaceGetPixelFormat(surface):0,surface?(uint32_t)IOSurfaceGetPlaneCount(surface):0,(uint32_t)plane,
                   d?(uint32_t)d.pixelFormat:0,offset,row,surface?IOSurfaceGetAllocSize(surface):0,d?d.width:0,d?d.height:0,
                   surface?IOSurfaceGetWidth(surface):0,surface?IOSurfaceGetHeight(surface):0,textureRotation(d),textureFlag(d,"framebufferOnly")};
 std::lock_guard<std::mutex> lock(gProblemLock);gSurfaceLastRefusal=r;
 // Bring-up: which surface is refused and why (WindowServer retries a layer's surface every frame): the first refusal of a surface ID,
 // then every 1000th.
 static uint32_t lastId;static uint64_t repeats;
 const uint32_t id=surface?IOSurfaceGetID(surface):0;repeats=id==lastId?repeats+1:0;lastId=id;
 if(!(repeats%1000))NSLog(@"native-metal: surface %#x refused at step %u: %c%c%c%c planes %u plane %u, %llux%llu, alloc %#llx, offset %#llx row %llu; "
   "texture pf %u %llux%llu usage %#lx storage %lu (repeat %llu)",id,step,(char)(r.format>>24),(char)(r.format>>16),(char)(r.format>>8),(char)r.format,
   r.planes,r.plane,(unsigned long long)r.surfaceWidth,(unsigned long long)r.surfaceHeight,(unsigned long long)r.allocation,(unsigned long long)offset,
   (unsigned long long)row,r.pixelFormat,(unsigned long long)r.width,(unsigned long long)r.height,d?(unsigned long)d.usage:0ul,d?(unsigned long)d.storageMode:0ul,
   (unsigned long long)repeats);
}
// A large two-plane YCbCr texture over a surface (WindowServer's 4096x2160 wallpapers: the login window's '444f' as YCBCR8_444_2P, the
// desktop's 'x420' as YCBCR10_420_2P and RGB10_420_2P) is converted here, once per surface contents, into an RGBA8 or RGB10A2 texture of
// what Metal reads. The runtime's own texture of it is an RGBA16F image of the converted texels plus a staging copy of the planes
// (about 100 MiB at 4K) per texture made, and the server makes one at every frame it is refused: refused, the wallpaper layer is never
// drawn, and the screen keeps whatever a window left where the desktop shows again. The cache answers the same texture while the
// surface's contents are unchanged (a new one when they change, the old one left to the command buffers that hold it). Formats: the converted
// 8-bit 500, 502, 503 (RGBA8) and their _sRGB twins 520, 522, 523 (an _sRGB texture of the same bytes), the converted 10-bit 505, 506,
// 507 (RGB10A2), and the code formats 540, 541, 542 and 543, 544, 545 (red Cr, green Y, blue Cb; RGBA8 and RGB10A2), for a texture the
// shaders only read. The matrix is the surface's IOSurfaceYCbCrMatrix (BT.601 without one, as Metal), the range its OSType's ('...f'
// full, else video); 10-bit codes are the high 10 bits of 16-bit words.
// A converted texture is a copy, but the server keeps its texture of a surface while the surface lives (a video's few pool surfaces,
// written again at every frame): each use of the texture (texture:index:stage:) converts again first where the surface's seed or a
// sparse sum of its luma changed since (the sum for writers that do not lock the surface: Aerials' lock-screen video showed its pool's
// first frames again and again, a9531ab).
struct YCbCrConversion {unsigned sub,bits,scale;bool codes;size_t w,h;std::vector<int32_t> table;};
// The texture weak: the server's references keep it, the cache does not.
struct ConvertedYCbCr {uint32_t surface,seed,format,sum;IOSurfaceRef source;YCbCrConversion conversion;__weak id<MTLTexture> texture;};
static std::mutex gConvertedLock;
static ConvertedYCbCr gConverted[4];
static std::atomic<uint64_t> gConvertedMade,gConvertedReused,gConvertedRefreshed;
static uint32_t lumaSum(IOSurfaceRef surface) {
 const uint8_t *y=(const uint8_t *)IOSurfaceGetBaseAddressOfPlane(surface,0);
 const size_t row=IOSurfaceGetBytesPerRowOfPlane(surface,0),h=IOSurfaceGetHeightOfPlane(surface,0);
 uint32_t sum=2166136261u;
 if(y && row && h>=64)for(size_t r=h/64;r<h;r+=h/32)for(size_t x=0;x<row;x+=97)sum=(sum^y[r*row+x])*16777619u;
 return sum;
}
// The surface's planes into the texture, bands of 64 rows on all cores.
static bool convertYCbCr(id<MTLTexture> texture,IOSurfaceRef surface,const YCbCrConversion &c) {
 if(IOSurfaceLock(surface,kIOSurfaceLockReadOnly,nullptr))return false;
 const uint8_t *luma=(const uint8_t *)IOSurfaceGetBaseAddressOfPlane(surface,0),*chroma=(const uint8_t *)IOSurfaceGetBaseAddressOfPlane(surface,1);
 const size_t lumaRow=IOSurfaceGetBytesPerRowOfPlane(surface,0),chromaRow=IOSurfaceGetBytesPerRowOfPlane(surface,1),w=c.w,h=c.h;
 const unsigned levels=1u<<c.bits,sub=c.sub,bits=c.bits,scale=c.scale;const bool codes=c.codes;
 const int32_t *yT=c.table.data(),*rCr=yT+levels,*gCb=rCr+levels,*gCr=gCb+levels,*bCb=gCr+levels;
 auto clamp=[scale](int32_t v)->uint32_t{v=(v+32768)>>16;return v<0?0u:(uint32_t)v>scale?scale:(uint32_t)v;};
 std::vector<uint32_t> pixels(w*h);
 uint32_t *const out=pixels.data();
 dispatch_apply((h+63)/64,dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE,0),^(size_t band) {
  for(size_t y=band*64;y<h && y<band*64+64;y++) {
   const uint8_t *yr=luma+y*lumaRow,*cr=chroma+(y>>(sub==2?1:0))*chromaRow;
   uint32_t *line=out+y*w;
   for(size_t x=0;x<w;x++) {
    const size_t cx=x>>(sub?1:0);
    unsigned Y,Cb,Cr;
    if(bits==8){Y=yr[x];Cb=cr[cx*2];Cr=cr[cx*2+1];}
    else{Y=((const uint16_t *)yr)[x]>>6;Cb=((const uint16_t *)cr)[cx*2]>>6;Cr=((const uint16_t *)cr)[cx*2+1]>>6;}
    const int32_t L=yT[Y];
    const uint32_t r=clamp(codes?rCr[Cr]:L+rCr[Cr]),g=clamp(L+gCb[Cb]+gCr[Cr]),b=clamp(codes?bCb[Cb]:L+bCb[Cb]);
    line[x]=bits==8?r|g<<8|b<<16|0xff000000u:r|g<<10|b<<20|0xc0000000u;
   }
  }
 });
 IOSurfaceUnlock(surface,kIOSurfaceLockReadOnly,nullptr);
 [texture replaceRegion:MTLRegionMake2D(0,0,w,h) mipmapLevel:0 withBytes:pixels.data() bytesPerRow:w*4];
 return true;
}
static id<MTLTexture> convertedYCbCrTexture(id device,MTLTextureDescriptor *d,IOSurfaceRef surface,NSUInteger plane) {
 // WindowServer's alone: a copy the CPU makes at encoding misses what the GPU has yet to write, and VTDecoderXPCService's HEVC decoder
 // reads its reference frames through such textures (the frames after a key frame grey but for what moves, until the next key frame).
 static const bool server=!strcmp(getprogname(),"WindowServer");
 if(!server)return nil;
 const NSUInteger f=d.pixelFormat;
 // sub: 2 4:2:0, 1 4:2:2, 0 4:4:4 (the format's last digit after 500/505/520/540/543: 0, 2, 3 / 0, 1, 2)
 unsigned sub=3,bits=8;bool codes=false,srgb=false;
 switch(f) {
  case 500: case 520: sub=2;break;
  case 502: case 522: sub=1;break;
  case 503: case 523: sub=0;break;
  case 505: sub=2;bits=10;break;
  case 506: sub=1;bits=10;break;
  case 507: sub=0;bits=10;break;
  case 540: sub=2;codes=true;break;
  case 541: sub=1;codes=true;break;
  case 542: sub=0;codes=true;break;
  case 543: sub=2;bits=10;codes=true;break;
  case 544: sub=1;bits=10;codes=true;break;
  case 545: sub=0;bits=10;codes=true;break;
 }
 srgb=f>=520 && f<=523;
 const size_t unit=bits==8?1:2;
 if(sub==3 || plane || IOSurfaceGetPlaneCount(surface)!=2 || (uint64_t)d.width*d.height<=1024*1024 || d.textureType!=MTLTextureType2D ||
    (d.usage&~(NSUInteger)(MTLTextureUsageShaderRead|MTLTextureUsagePixelFormatView)))return nil;
 const size_t w=IOSurfaceGetWidthOfPlane(surface,0),h=IOSurfaceGetHeightOfPlane(surface,0);
 if(w!=d.width || h!=d.height || IOSurfaceGetBytesPerElementOfPlane(surface,0)!=unit || IOSurfaceGetBytesPerElementOfPlane(surface,1)!=2*unit ||
    IOSurfaceGetWidthOfPlane(surface,1)<(w+(sub?1:0))>>(sub?1:0) || IOSurfaceGetHeightOfPlane(surface,1)<(h+(sub==2?1:0))>>(sub==2?1:0))return nil;
 const uint32_t sid=IOSurfaceGetID(surface),seed=IOSurfaceGetSeed(surface),sum=lumaSum(surface);
 {
  std::lock_guard<std::mutex> lock(gConvertedLock);
  for(ConvertedYCbCr &entry:gConverted)
   if(entry.surface==sid && entry.seed==seed && entry.sum==sum && entry.format==f)
    if(id<MTLTexture> cached=entry.texture){gConvertedReused++;return cached;}
 }
 const uint32_t ostype=IOSurfaceGetPixelFormat(surface);
 const bool full=(ostype&0xff)=='f';
 double kr=0.299,kb=0.114;
 if(CFTypeRef value=IOSurfaceCopyValue(surface,CFSTR("IOSurfaceYCbCrMatrix"))) {
  if(CFGetTypeID(value)==CFStringGetTypeID()) {
   if(CFEqual(value,CFSTR("ITU_R_709_2")) || CFEqual(value,CFSTR("SMPTE_240M_1995"))){kr=0.2126;kb=0.0722;}
   else if(CFEqual(value,CFSTR("ITU_R_2020"))){kr=0.2627;kb=0.0593;}
  }
  CFRelease(value);
 }
 // Codes to the output's channels in 16.16 fixed point: y' from the luma's range, each chroma about its middle, then the matrix; the
 // code formats read each code alone, code / (2^bits - 1).
 const unsigned levels=1u<<bits,top=levels-1,scale=bits==8?255:1023;
 const double kg=1-kr-kb,mid=levels/2,yo=full?0:16<<(bits-8),ys=full?1.0/top:1.0/(219<<(bits-8)),cs=full?1.0/top:1.0/(224<<(bits-8));
 YCbCrConversion conversion{sub,bits,scale,codes,w,h,std::vector<int32_t>((size_t)levels*5)};
 int32_t *yT=conversion.table.data(),*rCr=yT+levels,*gCb=rCr+levels,*gCr=gCb+levels,*bCb=gCr+levels;
 for(unsigned i=0;i<levels;i++) {
  const double y=codes?(double)i/top:(i-yo)*ys,c=(i-mid)*cs;
  yT[i]=(int32_t)lround(y*scale*65536);
  rCr[i]=(int32_t)lround((codes?(double)i/top:2*(1-kr)*c)*scale*65536);bCb[i]=(int32_t)lround((codes?(double)i/top:2*(1-kb)*c)*scale*65536);
  gCb[i]=codes?0:(int32_t)lround(-2*(1-kb)*kb/kg*c*scale*65536);gCr[i]=codes?0:(int32_t)lround(-2*(1-kr)*kr/kg*c*scale*65536);
 }
 const MTLPixelFormat out=bits==8?(srgb?MTLPixelFormatRGBA8Unorm_sRGB:MTLPixelFormatRGBA8Unorm):MTLPixelFormatRGB10A2Unorm;
 MTLTextureDescriptor *rgba=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:out width:w height:h mipmapped:NO];
 rgba.usage=MTLTextureUsageShaderRead;
 id<MTLTexture> texture=[device newTextureWithDescriptor:rgba];
 if(!texture)return nil;
 const uint64_t began=nowUs();
 if(!convertYCbCr(texture,surface,conversion))return nil;
 gConvertedMade++;
 NSLog(@"native-metal: surface %#x (%c%c%c%c seed %u) converted to a %zux%zu %s texture for format %lu in %llu ms (made %llu, reused %llu)",sid,
  (char)(ostype>>24),(char)(ostype>>16),(char)(ostype>>8),(char)ostype,seed,w,h,bits==8?"RGBA8":"RGB10A2",(unsigned long)f,
  (unsigned long long)((nowUs()-began)/1000),(unsigned long long)gConvertedMade.load(),(unsigned long long)gConvertedReused.load());
 std::lock_guard<std::mutex> lock(gConvertedLock);
 static unsigned next;
 ConvertedYCbCr *slot=nullptr;   // the surface's own entry for this format (its contents changed), else the next in turn
 for(ConvertedYCbCr &entry:gConverted)if(entry.texture && entry.surface==sid && entry.format==f)slot=&entry;
 if(!slot)slot=&gConverted[next++%4];
 if(slot->source)CFRelease(slot->source);
 slot->surface=sid;slot->seed=seed;slot->sum=sum;slot->format=(uint32_t)f;slot->source=(IOSurfaceRef)CFRetain(surface);
 slot->conversion=std::move(conversion);slot->texture=texture;
 return texture;
}
// Before a use of a converted texture: convert its surface again where its contents changed since the last conversion.
static void refreshConvertedYCbCr(id<MTLTexture> texture) {
 if(!texture)return;
 std::lock_guard<std::mutex> lock(gConvertedLock);
 for(ConvertedYCbCr &entry:gConverted) {
  if(entry.texture!=texture || !entry.source)continue;
  const uint32_t seed=IOSurfaceGetSeed(entry.source),sum=lumaSum(entry.source);
  if(seed==entry.seed && sum==entry.sum)return;
  if(convertYCbCr(texture,entry.source,entry.conversion)){entry.seed=seed;entry.sum=sum;gConvertedRefreshed++;}
  return;
 }
}
static void noteFormat(uint32_t format,bool made) {
 std::lock_guard<std::mutex> lock(gProblemLock);
 if(!made)gTextureRefusals++;
 for(unsigned i=0;i<gFormatCount;i++)if(gFormats[i]==format)return;
 if(gFormatCount<8)gFormats[gFormatCount++]=format;
}
// The system's own front end (MTLCompiler.framework, which MTLCompilerService runs for Apple's newLibraryWithSource: and stitched
// libraries) answers a request over raw OS_xpc to com.apple.MTLCompilerService, keeping Apple's LLVM (1824 weak-def template symbols
// that dyld coalesces with an app's own LLVM such as Blender's liboslexec) out of the client process.
// A request's reply depends only on its bytes and the compiler, so writable same-user caches share it
// (native-metal-shaders/SHA256.reply, SHA-256 of the compiler version identity, the request type and its bytes): an
// app that compiles its shaders from source at every launch compiles each one once. A file is the magic, the warning and metallib
// lengths and the SHA-256 of both, then both; it is written to a temporary name and renamed, and one that does not check out is
// compiled again. Failures are not kept. NATIVE_METAL_NO_SHADER_CACHE=1 turns it off.
// The directory is the same-user shared one, else the directory the device's pipeline cache opened in (gCacheRoot), which the
// plugin has found writable under the process's sandbox, else the user's Caches directory.
static std::string gCacheRoot;   // the pipeline cache directory the device opened with (native_bridge_metal_open)
// The system shader cache as this process uses it (native_bridge_metal_system_cache): 0 not named, 1 read as a layer, 2 filled by
// this process, 3 refused; its directory or the refusal's reason; and the compiler replies the layer answered.
static int gSystemCacheState;
static std::string gSystemCacheText;
static std::atomic<uint64_t> gCompileSystem;
struct NBShaderCacheHeader {uint32_t magic,warningBytes;uint64_t metallibBytes;unsigned char digest[CC_SHA256_DIGEST_LENGTH];};
static const uint32_t kNBShaderCacheMagic=0x3143534e;   // "NSC1"
static NSString *shaderCacheName(const unsigned char uuid[16],uint32_t type,const std::vector<uint8_t> &request) {
 CC_SHA256_CTX context;CC_SHA256_Init(&context);
 CC_SHA256_Update(&context,uuid,16);CC_SHA256_Update(&context,&type,sizeof type);
 CC_SHA256_Update(&context,request.data(),(CC_LONG)request.size());
 unsigned char key[CC_SHA256_DIGEST_LENGTH];CC_SHA256_Final(key,&context);
 char name[2*CC_SHA256_DIGEST_LENGTH+8];
 for(int i=0;i<CC_SHA256_DIGEST_LENGTH;i++)snprintf(name+2*i,3,"%02x",key[i]);
 strlcat(name,".reply",sizeof name);
 return @(name);
}
static const std::vector<SandboxShaderCacheDir> &shaderCacheDirectories() {
 static std::vector<SandboxShaderCacheDir> *directories;
 static dispatch_once_t once;
 dispatch_once(&once,^{
  directories=new std::vector<SandboxShaderCacheDir>();
  if(getenv("NATIVE_METAL_NO_SHADER_CACHE"))return;
  char user[PATH_MAX]={};
  const size_t length=confstr(_CS_DARWIN_USER_CACHE_DIR,user,sizeof user);
  const std::string darwinUser=(length && length<=sizeof user && user[0]=='/')?std::string(user):std::string();
  NSString *ownerId=NSBundle.mainBundle.bundleIdentifier;
  std::string owner=ownerId.length?std::string(ownerId.UTF8String):(getprogname()?std::string(getprogname()):std::string());
  NSString *caches=NSSearchPathForDirectoriesInDomains(NSCachesDirectory,NSUserDomainMask,YES).firstObject;
  const std::string legacy=caches.isAbsolutePath?std::string(caches.UTF8String):std::string();
  *directories=sandboxShaderCacheDirectories(gSystemCacheState,gCacheRoot,sharedShaderCacheDirectory(),darwinUser,owner,legacy);
 });
 return *directories;
}
static bool shaderCacheDecode(NSData *file,NSData **metallib,NSString **warnings) {
 NBShaderCacheHeader header;
 if(file.length<sizeof header)return false;
 memcpy(&header,file.bytes,sizeof header);
 if(header.magic!=kNBShaderCacheMagic || !header.metallibBytes || sizeof header+header.warningBytes+header.metallibBytes!=file.length)return false;
 const uint8_t *payload=(const uint8_t *)file.bytes+sizeof header;
 unsigned char digest[CC_SHA256_DIGEST_LENGTH];
 CC_SHA256(payload,(CC_LONG)(header.warningBytes+header.metallibBytes),digest);
 if(memcmp(digest,header.digest,sizeof digest))return false;
 *warnings=header.warningBytes?[[NSString alloc] initWithBytes:payload length:header.warningBytes encoding:NSUTF8StringEncoding]:nil;
 *metallib=[NSData dataWithBytes:payload+header.warningBytes length:(NSUInteger)header.metallibBytes];
 return true;
}
// Check each permitted cache directory in priority order (Apple-shaped decimal names in per-owner com.apple.metal and
// legacy SHA256.reply in fallback directories), then the read-only system cache layer when enabled.
static bool shaderCacheRead(NSString *name,NSData **metallib,NSString **warnings) {
 if(!name)return false;
 const std::string key(name.UTF8String);
 for(const auto &dir : shaderCacheDirectories()) {
  const std::string fileName=sandboxShaderCacheFilename(key,dir.useMetalName);
  if(fileName.empty())continue;
  NSString *path=@((dir.path+"/"+fileName).c_str());
  NSData *file=[NSData dataWithContentsOfFile:path options:NSDataReadingMappedIfSafe error:nil];
  if(shaderCacheDecode(file,metallib,warnings))return true;
 }
 if(gSystemCacheState!=1 || getenv("NATIVE_METAL_NO_SHADER_CACHE"))return false;
 size_t length=0;
 uint8_t *bytes=nmb_system_cache_read([@"native-metal-shaders/" stringByAppendingString:name].UTF8String,256u<<20,&length);
 if(!bytes)return false;
 const bool good=shaderCacheDecode([NSData dataWithBytesNoCopy:bytes length:length freeWhenDone:YES],metallib,warnings);
 nmb_system_cache_verdict(good,length);
 if(good)gCompileSystem++;
 return good;
}
static void shaderCacheWrite(NSString *name,NSData *metallib,NSString *warnings) {
 if(!name || !metallib.length)return;
 const auto &dirs=shaderCacheDirectories();
 if(dirs.empty())return;
 NSData *warned=[warnings dataUsingEncoding:NSUTF8StringEncoding];
 NBShaderCacheHeader header={kNBShaderCacheMagic,(uint32_t)warned.length,metallib.length,{}};
 NSMutableData *file=[NSMutableData dataWithCapacity:sizeof header+warned.length+metallib.length];
 [file appendBytes:&header length:sizeof header];
 if(warned.length)[file appendData:warned];
 [file appendData:metallib];
 uint8_t *bytes=(uint8_t *)file.mutableBytes;
 CC_SHA256(bytes+sizeof header,(CC_LONG)(warned.length+metallib.length),((NBShaderCacheHeader *)bytes)->digest);
 const std::string key(name.UTF8String);
 for(const auto &dir : dirs) {
  NSDictionary *attrs=dir.worldReadable?nil:@{NSFilePosixPermissions:@0700};
  if(![[NSFileManager defaultManager] createDirectoryAtPath:@(dir.path.c_str()) withIntermediateDirectories:YES
      attributes:attrs error:nil])continue;
  const std::string fileName=sandboxShaderCacheFilename(key,dir.useMetalName);
  if(fileName.empty())continue;
  if(sandboxShaderCacheWriteAtomic(dir.path+"/"+fileName,dir.useMetalName,dir.worldReadable,file.bytes,file.length))return;
 }
}
// For refusal texts: the compiler version directory ("32023", ...) and stitched libraries made and refused.
static char gCompilerLoaded[16]="untried";
static std::atomic<uint32_t> gStitchMade,gStitchFailed;
static const uint64_t kDefaultLLVMVersion=0x7d17;   // 32023, the stock macOS compiler version directory
static dispatch_queue_t gXpcQueue;
// The XPC event handler runs under XPC's event barrier and takes no lock, so synchronous send never deadlocks.
static std::mutex gXpcLock;                          // guards gXpcConn/gXpcConnGen/gXpcDead; never held across the send
static std::mutex gXpcExchangeLock;                  // serializes one request at a time; never taken in the event handler
static xpc_connection_t gXpcConn;
static std::atomic<uint64_t> gXpcConnGen{0};
static std::shared_ptr<std::atomic<bool>> gXpcDead;
static char gCompilerVersion[16];
static unsigned char gCompilerUuid[16];

static bool xpcCodeGen(uint32_t type,const std::vector<uint8_t> &request,NSData **metallib,NSString **warnings,NSString **failure) {
 *metallib=nil;*warnings=nil;*failure=nil;
 std::lock_guard<std::mutex> exchange(gXpcExchangeLock);
 NSString *transport=nil;
 for(unsigned attempt=0;attempt<2;attempt++) {
  xpc_connection_t conn=nullptr;uint64_t connGen=0;std::shared_ptr<std::atomic<bool>> dead;
  {
   std::lock_guard<std::mutex> hold(gXpcLock);
   if(gXpcConn) {
    conn=gXpcConn;connGen=gXpcConnGen.load(std::memory_order_relaxed);dead=gXpcDead;
   } else {
    conn=xpc_connection_create("com.apple.MTLCompilerService",gXpcQueue);
    if(!conn){transport=@"xpc_connection_create failed";break;}
    connGen=gXpcConnGen.fetch_add(1,std::memory_order_relaxed)+1;
    dead=std::make_shared<std::atomic<bool>>(false);
    gXpcConn=conn;gXpcConnGen.store(connGen,std::memory_order_relaxed);gXpcDead=dead;
    xpc_connection_set_event_handler(conn,^(xpc_object_t event) {
     if(xpc_get_type(event)==XPC_TYPE_ERROR)dead->store(true,std::memory_order_release);
    });
    xpc_connection_set_target_queue(conn,gXpcQueue);
    xpc_connection_resume(conn);
   }
  }
  xpc_object_t message=xpc_dictionary_create(nullptr,nullptr,0);
  xpc_dictionary_set_uint64(message,"requestType",type);
  xpc_object_t data=xpc_data_create(request.data(),request.size());
  xpc_dictionary_set_value(message,"data",data);
  xpc_dictionary_set_uint64(message,"llvmVersion",strtoul(gCompilerVersion,nullptr,10)?:kDefaultLLVMVersion);
  xpc_dictionary_set_uint64(message,"connectionId",nbCompilerConnectionId(getpid(),connGen));
  const char *prog=getprogname();
  xpc_dictionary_set_string(message,"client_name",prog?prog:"native-metal");
  xpc_object_t reply=xpc_connection_send_message_with_reply_sync(conn,message);
  if(reply && xpc_get_type(reply)!=XPC_TYPE_ERROR) {
   uint64_t status=xpc_dictionary_get_uint64(reply,"error");
   const char *why=xpc_dictionary_get_string(reply,"errorMessage");
   size_t length=0;const void *bytes=nullptr;
   xpc_object_t answer=xpc_dictionary_get_value(reply,"reply");
   if(answer && xpc_get_type(answer)==XPC_TYPE_DATA){bytes=xpc_data_get_bytes_ptr(answer);length=xpc_data_get_length(answer);}
   uint32_t header=0,warning=0;
   if(status || !nbParseCompilerReply((const uint8_t *)bytes,length,&header,&warning)) {
    if(!status && bytes && length>=16)*failure=@"the Metal compiler service's reply is malformed";
    else *failure=why && *why?@(why):[NSString stringWithFormat:@"the Metal compiler service failed (status %llu)",status];
   } else {
    if(warning)*warnings=[[NSString alloc] initWithBytes:(const uint8_t *)bytes+header length:warning encoding:NSUTF8StringEncoding];
    *metallib=[NSData dataWithBytes:(const uint8_t *)bytes+header+warning length:length-header-warning];
   }
   return true;
  }
  const bool interrupted=reply && xpc_equal(reply,XPC_ERROR_CONNECTION_INTERRUPTED);
  const bool invalid=reply && xpc_equal(reply,XPC_ERROR_CONNECTION_INVALID);
  transport=invalid?@"the connection is invalid (launchd may know no such mach service here)"
          :interrupted?@"the connection was interrupted (the service exited)"
          :dead && dead->load(std::memory_order_acquire)?@"the connection died"
          :@"the service did not answer";
  {
   std::lock_guard<std::mutex> hold(gXpcLock);
   if(gXpcConn==conn && gXpcConnGen.load(std::memory_order_relaxed)==connGen) {
    xpc_connection_cancel(conn);
    gXpcConn=nullptr;gXpcDead=nullptr;
   }
  }
  if(!invalid && interrupted && attempt==0)continue;
  break;
 }
 static std::atomic<uint32_t> transportLogged;
 if(transportLogged.fetch_add(1)<4)
  NBLOG(@"native-metal: the Metal compiler service transport failed (%@); refusing",transport);
 *failure=[NSString stringWithFormat:@"the Metal compiler service transport failed (%@)",transport];
 return false;
}
static NSData *codeGenRequest(uint32_t type,const std::vector<uint8_t> &request,NSString **warnings,NSString **failure) {
 static dispatch_once_t once;
 dispatch_once(&once,^{
  gXpcQueue=dispatch_queue_create("org.erhai.metal-compiler",nullptr);
  // Read the compiler version directory from Metal.framework's __cstring without mapping MTLCompiler.framework.
  static const char kFrameworkVersions[]="/System/Library/PrivateFrameworks/MTLCompiler.framework/Versions";
  unsigned long version=0;
  for(uint32_t i=0,n=_dyld_image_count();i<n && !version;i++) {
   const char *name=_dyld_get_image_name(i);
   if(!name || !strstr(name,"/Metal.framework/") || strcmp(strrchr(name,'/'),"/Metal"))continue;
   unsigned long size=0;
   const char *strings=(const char *)getsectiondata((const struct mach_header_64 *)_dyld_get_image_header(i),"__TEXT","__cstring",&size);
   version=nbExtractCompilerVersionFromCString(strings,size);
  }
  if(!version) {
   for(NSString *entry in [[NSFileManager defaultManager] contentsOfDirectoryAtPath:@(kFrameworkVersions) error:nil]) {
    const unsigned long got=strtoul(entry.UTF8String,nullptr,10);
    if(got>version && [entry isEqualToString:[NSString stringWithFormat:@"%lu",got]])version=got;
   }
  }
  if(!version)version=kDefaultLLVMVersion;
  snprintf(gCompilerVersion,sizeof gCompilerVersion,"%lu",version);
  strlcpy(gCompilerLoaded,gCompilerVersion,sizeof gCompilerLoaded);
  GLOG(@"native-metal: Metal compiler service version %s (the request's llvmVersion)",gCompilerVersion);
  CC_SHA256_CTX context;CC_SHA256_Init(&context);
  CC_SHA256_Update(&context,gCompilerVersion,(CC_LONG)strlen(gCompilerVersion));
  CC_SHA256_Update(&context,"/MTLCompiler",12);
  unsigned char digest[CC_SHA256_DIGEST_LENGTH];CC_SHA256_Final(digest,&context);
  memcpy(gCompilerUuid,digest,16);
 });
 NSString *cachedName=shaderCacheName(gCompilerUuid,type,request);
 NSData *kept=nil;NSString *keptWarnings=nil;
 if(shaderCacheRead(cachedName,&kept,&keptWarnings)) {
  gCompileCached++;
  *warnings=keptWarnings;*failure=nil;
  return kept;
 }
 NSData *metallib=nil;NSString *warned=nil,*message=nil;
 const uint64_t compileBegan=nowUs();
 (void)xpcCodeGen(type,request,&metallib,&warned,&message);
 gTimeCompile.add(compileBegan);
 *warnings=warned;*failure=message;
 if(!message)shaderCacheWrite(cachedName,metallib,warned);
 return message?nil:metallib;
}
// Metal source, request 13: two little-endian u64 lengths, the source NUL-padded to a multiple of 4 bytes and the arguments
// NUL-terminated.
// DEBUG: NATIVE_METAL_DUMP_TESS=1 writes to standard error every Metal source with a patch function, and every tessellation
// pipeline's tessellation state and vertex inputs (what an app's tessellation asks of the bridge).
static const bool gDumpTessellation=getenv("NATIVE_METAL_DUMP_TESS")!=nullptr;
static void dumpText(NSString *text) {NSData *bytes=[text dataUsingEncoding:NSUTF8StringEncoding];(void)!write(2,bytes.bytes,bytes.length);}
static NSData *compileMetalSource(NSString *source,NSString *arguments,NSString **warnings,NSString **failure) {
 if(gDumpTessellation && [source containsString:@"[[patch"])
  dumpText([NSString stringWithFormat:@"\n=== native-metal tessellation source (options %@) ===\n%@\n=== end ===\n",arguments,source]);
 NSData *text=[source dataUsingEncoding:NSUTF8StringEncoding];
 // The sandboxed compiler service (com.apple.mtlcompilerservice.sb) cannot touch the client's temp dir, so strip -fmodules-cache-path=.
 const std::string sent=nbStripModulesCachePath(arguments.UTF8String?:"");
 const char *options=sent.c_str();
 const uint64_t sourceBytes=(text.length+1+3)&~uint64_t(3),optionBytes=strlen(options)+1;
 std::vector<uint8_t> request(16+sourceBytes+optionBytes,0);
 memcpy(request.data(),&sourceBytes,8);memcpy(request.data()+8,&optionBytes,8);
 memcpy(request.data()+16,text.bytes,text.length);memcpy(request.data()+16+sourceBytes,options,optionBytes);
 return codeGenRequest(13,request,warnings,failure);
}
// The front end's arguments for a set of compile options, as Metal passes them: the language version, math mode and FP32 functions,
// invariance, size optimization and the preprocessor macros; module caches in this process's temporary directory, which a sandboxed
// client may write.
static NSString *compileArgument(NSString *text) {
 if([text rangeOfCharacterFromSet:[NSCharacterSet characterSetWithCharactersInString:@" \t\"\\'"]].location==NSNotFound)return text;
 NSString *escaped=[[text stringByReplacingOccurrencesOfString:@"\\" withString:@"\\\\"] stringByReplacingOccurrencesOfString:@"\"" withString:@"\\\""];
 return [NSString stringWithFormat:@"\"%@\"",escaped];
}
static NSString *compileArguments(MTLCompileOptions *options) {
 NSMutableArray<NSString *> *arguments=[NSMutableArray arrayWithObjects:@"--driver-mode=metal",@"-x",@"metal",nil];
 const NSUInteger version=options && options.languageVersion?(NSUInteger)options.languageVersion:(NSUInteger)MTLLanguageVersion3_1;
 const unsigned major=(unsigned)(version>>16),minor=(unsigned)(version&0xffff);
 [arguments addObject:[NSString stringWithFormat:major>=3?@"-std=metal%u.%u":@"-std=ios-metal%u.%u",major,minor]];
 const SEL modeSelector=sel_registerName("mathMode"),functionsSelector=sel_registerName("mathFloatingPointFunctions");
 NSString *modeName=nil,*functionsName=nil;
 if([options respondsToSelector:modeSelector] && [options respondsToSelector:functionsSelector]) {
  switch(((NSInteger (*)(id,SEL))objc_msgSend)(options,modeSelector)) {
   case MTLMathModeSafe:modeName=@"safe";break;
   case MTLMathModeRelaxed:modeName=@"relaxed";break;
   case MTLMathModeFast:modeName=@"fast";break;
  }
  switch(((NSInteger (*)(id,SEL))objc_msgSend)(options,functionsSelector)) {
   case MTLMathFloatingPointFunctionsFast:functionsName=@"fast";break;
   case MTLMathFloatingPointFunctionsPrecise:functionsName=@"precise";break;
  }
 }
 if(modeName && functionsName) {
  [arguments addObject:[@"-fmetal-math-mode=" stringByAppendingString:modeName]];
  [arguments addObject:[@"-fmetal-math-fp32-functions=" stringByAppendingString:functionsName]];
 } else {
  const BOOL fast=options?((BOOL (*)(id,SEL))objc_msgSend)(options,sel_registerName("fastMathEnabled")):YES;
  [arguments addObject:fast?@"-ffast-math":@"-fno-fast-math"];
 }
 if(options.preserveInvariance)[arguments addObject:@"-fpreserve-invariance"];
 if(options.optimizationLevel==MTLLibraryOptimizationLevelSize)[arguments addObject:@"-Os"];
 [options.preprocessorMacros enumerateKeysAndObjectsUsingBlock:^(NSString *name,NSObject *value,BOOL *) {
  [arguments addObject:compileArgument([NSString stringWithFormat:@"-D%@=%@",name,value])];
 }];
 [arguments addObject:compileArgument([@"-fmodules-cache-path=" stringByAppendingString:[NSTemporaryDirectory() stringByAppendingPathComponent:@"m2v-msl"]])];
 // The caller's additional compiler arguments (MTLCompileOptions additionalCompilerArguments), already in compiler syntax rather than
 // one argument to quote: Core Image's runtime header needs its own macro definitions when it emits MSL.
 SEL extraSelector=sel_registerName("additionalCompilerArguments");
 if([options respondsToSelector:extraSelector]) {
  id extra=((id (*)(id,SEL))objc_msgSend)(options,extraSelector);
  if([extra isKindOfClass:[NSString class]] && [extra length]) {
   [arguments addObject:extra];
   static std::atomic_flag noted=ATOMIC_FLAG_INIT;
   if(!noted.test_and_set(std::memory_order_relaxed))
    os_log(OS_LOG_DEFAULT,"native-metal: compiler-extra-args-v1 forwarded");
  }
 }
 return [arguments componentsJoinedByString:@" "];
}
static NSError *nbError(NSString *why) {
 return [NSError errorWithDomain:@"org.blu-sharky.native-metal" code:-1 userInfo:@{NSLocalizedDescriptionKey:why?:@"refused"}];
}
static NSString *lastError() {return [NSString stringWithUTF8String:nmb_last_error()];}
// The render pipeline journal: one line per render pipeline creation (when, on which thread, how long, the outcome, both functions with
// every constant value, the attachments, blending and vertex descriptor) appended to pipelines.log in the runtime's cache directory, which
// the board log exports with the caches (CacheExport.h): every pipeline a boot made, or was refused, can be made again on the host.
static std::mutex &gJournalLock=*new std::mutex;   // never destroyed (see gAskedLock)
static std::string gJournalPath;
static uint64_t gJournalBegan;
static void journal(const std::string &line) {
 if(gJournalPath.empty())return;
 std::lock_guard<std::mutex> lock(gJournalLock);
 if(FILE *f=fopen(gJournalPath.c_str(),"a")){fwrite(line.data(),1,line.size(),f);fputc('\n',f);fclose(f);}
 // A test boot ends in a reset: every 32 lines the file is synced to disk.
 static uint32_t lines=0;
 if(++lines%32==0){const int fd=open(gJournalPath.c_str(),O_RDONLY);if(fd>=0){fsync(fd);close(fd);}}
}

// A selector this file lacks (iPadOS 27's QuartzCore sends setResponsibleTaskIDs:count: to every command buffer, which 17 never did): answered
// once as a no-op returning nil/0, and noted once, instead of the NSInvalidArgumentException that ended the render server. respondsToSelector:
// still answers NO, so a caller that asks first keeps its own fallback.
static NSMethodSignature *missingSignature(id self,SEL selector) {
 static std::mutex lock;static std::unordered_set<std::string> seen;
 std::string key=std::string(class_getName(object_getClass(self)))+" "+sel_getName(selector);
 {std::lock_guard<std::mutex> hold(lock);if(!seen.insert(key).second)return [NSMethodSignature signatureWithObjCTypes:"@@:"];}
 if(gMissing)gMissing(class_getName(object_getClass(self)),sel_getName(selector));
 // In the unified log too: a client's row keeps only its latest problem, and a later refusal hid which selector a framework sent.
 os_log(OS_LOG_DEFAULT,"native-metal: missing %{public}s (answered nil)",key.c_str());
 noteProblem([NSString stringWithFormat:@"missing %s (answered nil)",key.c_str()]);
 return [NSMethodSignature signatureWithObjCTypes:"@@:"];
}
// The objects declare their Metal protocols, so a selector they lack can come with the protocol's own signature: a void method takes
// no return value (setting one traps in NSInvocation, SpringBoard crashed at launch) and a struct or double is answered with zeroes
// of its own size.
static void answerMissing(NSInvocation *invocation) {
 const NSUInteger length=invocation.methodSignature.methodReturnLength;
 if(!length)return;
 alignas(16) unsigned char zero[256]={};
 if(length<=sizeof zero)[invocation setReturnValue:zero];
}

@interface NBObject : NSObject
@property(atomic,copy) NSString *label;
// A command buffer names the object from now on (YES) until it completed or went (NO): a buffer or a texture is not discarded
// meanwhile (nmb_buffer_hold). YES where the object is discarded as the hold begins. Nothing for any other object.
- (BOOL)purgeHold:(BOOL)hold;
@end
// What the caller asked of setPurgeableState: (MTLResource, MTLHeap), for the telemetry's PG row: how much memory the process has declared
// discardable. [0..2] requests on buffers, textures, heaps; [3] bytes of the objects whose state is Volatile now, [4] of those whose
// state is Empty now; [5] bytes ever made volatile or empty, [6] bytes made non-volatile again, [7] the largest such object. An
// object carries which of [3] and [4] counts it (`counted`), so the two are exact for the states the caller was last told: one the
// bridge discarded since (NativeMetalPurge.rs) stays under Volatile until the caller asks again, and the bytes discarded now are the
// PGb row's.
static std::atomic<uint64_t> gPurgeable[8];
static void countPurgeable(uint8_t &counted,uint8_t slot,uint64_t bytes) {
 if(counted==slot)return;
 if(counted)gPurgeable[counted].fetch_sub(bytes,std::memory_order_relaxed);
 if(slot)gPurgeable[slot].fetch_add(bytes,std::memory_order_relaxed);
 if(slot && !counted) {
  gPurgeable[5].fetch_add(bytes,std::memory_order_relaxed);
  uint64_t big=gPurgeable[7].load(std::memory_order_relaxed);
  while(bytes>big && !gPurgeable[7].compare_exchange_weak(big,bytes,std::memory_order_relaxed)){}
 } else if(!slot && counted) gPurgeable[6].fetch_add(bytes,std::memory_order_relaxed);
 counted=slot;
}
static void armPurgeAge();
// A command names a buffer or texture that is discarded: its caller did not set it NonVolatile first, which Metal's contract asks
// for, and the command will find the resource placed again and emptied (what a purged resource shows on any GPU). Such a caller
// shows wrong pixels wherever the system purges, and here whenever a resource stays Volatile and idle for the purge age, so the
// first four distinct callers are kept with their call stacks, taken on the calling thread: for the telemetry's PU rows in the
// render server, and one line each in the system log of any process with diag=1 or log-gpu=1.
struct LateUse {uint64_t count;int depth;void *frames[10];};
static std::mutex gLateUseLock;
static LateUse gLateUses[4];
static unsigned gLateUseSites;
static std::atomic<uint64_t> gLateUseCount;
// A return address as its image and offset, for a line that names a caller without symbols.
static void lateUseFrame(const void *address,char *out,size_t size) {
 Dl_info info={};
 if(dladdr(address,&info) && info.dli_fbase) {
  const char *name=info.dli_fname?strrchr(info.dli_fname,'/'):nullptr;
  snprintf(out,size,"%.14s+%llx",name?name+1:"?",(unsigned long long)((uintptr_t)address-(uintptr_t)info.dli_fbase));
 } else snprintf(out,size,"%llx",(unsigned long long)(uintptr_t)address);
}
__attribute__((noinline)) static void noteLateUse() {
 gLateUseCount++;
 void *stack[12];
 const int depth=backtrace(stack,12);
 // Without this function and the command buffer's own: : the frontend method that named the resource, then its callers.
 const int skip=2,kept=std::max(0,std::min(depth-skip,10));
 std::lock_guard<std::mutex> lock(gLateUseLock);
 for(unsigned i=0;i<gLateUseSites;i++)
  if(gLateUses[i].depth==kept && !memcmp(gLateUses[i].frames,stack+skip,sizeof(void *)*(size_t)kept)){gLateUses[i].count++;return;}
 if(gLateUseSites==4)return;
 LateUse &site=gLateUses[gLateUseSites++];
 site.count=1;site.depth=kept;memcpy(site.frames,stack+skip,sizeof(void *)*(size_t)kept);
 if(!diagOn() && !logGpuOn())return;
 char text[10][32]={};
 for(int f=0;f<kept;f++)lateUseFrame(site.frames[f],text[f],sizeof text[f]);
 os_log(OS_LOG_DEFAULT,"NativeAdrenoMetal late use: a command names a discarded resource whose caller did not set it NonVolatile | "
  "%{public}s %{public}s %{public}s %{public}s %{public}s %{public}s %{public}s %{public}s",text[0],text[1],text[2],text[3],text[4],
  text[5],text[6],text[7]);
}
// The bridge's answer to setPurgeableState: (0: the call failed) as Metal's, counted. `before` is the state before the call (the
// state now for a query); the state after is the one asked, but Volatile asked of an Empty object leaves it Empty, as Metal does.
static MTLPurgeableState notePurgeable(unsigned kind,uint64_t answer,MTLPurgeableState asked,uint64_t bytes,uint8_t &counted,const char *what) {
 if(!answer){NBLOG(@"native-metal: %s setPurgeableState refused: %@",what,lastError());return (MTLPurgeableState)0;}
 // The contents were discarded and the object could not be placed again: it stays without memory, the answer is still Empty, and
 // its next use tries again and fails as an allocation fails.
 if(answer&NMB_PURGE_AGAIN_FAILED)NBLOG(@"native-metal: %s could not be placed again after its discard: %@",what,lastError());
 const MTLPurgeableState before=(MTLPurgeableState)(answer&0xff);
 gPurgeable[kind].fetch_add(1,std::memory_order_relaxed);
 const MTLPurgeableState after=asked==MTLPurgeableStateKeepCurrent || (answer&NMB_PURGE_AGAIN_FAILED) ||
                               (before==MTLPurgeableStateEmpty && asked==MTLPurgeableStateVolatile)?before:asked;
 countPurgeable(counted,after==MTLPurgeableStateVolatile?3:after==MTLPurgeableStateEmpty?4:0,bytes);
 // An object that may be discarded by age: the timer runs while there is one.
 if(after==MTLPurgeableStateVolatile || after==MTLPurgeableStateEmpty)armPurgeAge();
 return before;
}

@implementation NBObject
- (id<MTLDevice>)device {return gDeviceObject;}
- (BOOL)purgeHold:(BOOL)hold {(void)hold;return NO;}
- (NSMethodSignature *)methodSignatureForSelector:(SEL)selector {
 NSMethodSignature *signature=[super methodSignatureForSelector:selector];
 return signature?signature:missingSignature(self,selector);
}
- (void)forwardInvocation:(NSInvocation *)invocation {answerMissing(invocation);}
// SPI that attributes a resource's memory to another process (iPadOS 27 QuartzCore sends it for every buffer and texture). Nothing to attribute.
- (void)setResponsibleProcess:(int)pid {(void)pid;}
@end

// ---- resources ----
// The wait takes a strong snapshot of already-committed buffers; new commits require the
// caller's usual resource synchronization. Storage dependency checks are in the runtime.
static NSMutableSet *gInFlight;
static void waitForResource(id resource);
// Resource SPI the runtime has no state for: no protected content (Metal's default options), and no owner transfer
// (memory attribution is the kernel driver's, by the importing task), refused as not supported.
#define NB_RESOURCE_SPI \
- (uint64_t)protectionOptions {return 0;} \
- (id<MTLHeap>)heap {return _parentHeap;} \
- (int)setOwnerWithIdentity:(unsigned)identity {(void)identity;return 46; /* KERN_NOT_SUPPORTED */} \
- (void)waitUntilComplete {waitForResource(self);}
// What this process's Metal calls asked for and still hold, against what the runtime holds for them (nmb_memory_row): [0] textures of
// their own memory, [1] buffers of their own memory, [2] heaps; bytes (the runtime's size of each) and counts. Views, textures over
// buffers, heaps or IOSurfaces and no-copy buffers own no memory of their own and are not counted.
static std::atomic<int64_t> gAskedBytes[3],gAskedCount[3];
static void noteAsked(unsigned kind,int64_t bytes){if(!bytes)return;gAskedBytes[kind]+=bytes;gAskedCount[kind]+=bytes>0?1:-1;}
// The counted textures and buffers themselves, for the largest of them (nmb_memory_top): bytes and what the texture is.
struct AskedRecord {uint64_t bytes;NmbTextureDescriptor texture;bool isTexture;};
// Never destroyed: an app's static destructors at exit() release Metal objects, whose tokens drop their records here after this
// file's own statics have gone (GFXBench's ~RenderInfo locked the destroyed mutex: system_error, abort at exit).
static std::mutex &gAskedLock=*new std::mutex;
static std::unordered_map<const void *,AskedRecord> &gAskedLive=*new std::unordered_map<const void *,AskedRecord>;
// Kept only while /private/var/ngpu/debug/client-mem exists when the process starts (the plugin's memory writer reads them).
static const bool gKeepAsked=access("/private/var/ngpu/debug/client-mem",F_OK)==0;
static void keepAsked(const void *object,const AskedRecord &record){
 if(!gKeepAsked)return;
 std::lock_guard<std::mutex> lock(gAskedLock);gAskedLive[object]=record;
}
static void dropAsked(const void *object){if(!gKeepAsked)return;std::lock_guard<std::mutex> lock(gAskedLock);gAskedLive.erase(object);}
// A counted resource's share, held by the resource and given back as it goes (the resources' own deallocs stay as the plugin build
// script rewrites them).
@interface NBAsked : NSObject
@property(nonatomic) unsigned kind;
@property(nonatomic) uint64_t bytes;
@end
@implementation NBAsked
- (void)dealloc {noteAsked(_kind,-(int64_t)_bytes);dropAsked((__bridge const void *)self);}
@end
static NBAsked *askedToken(unsigned kind,uint64_t bytes,const NmbTextureDescriptor &descriptor) {
 if(!bytes)return nil;
 NBAsked *token=[NBAsked new];token.kind=kind;token.bytes=bytes;noteAsked(kind,(int64_t)bytes);
 if(kind<2)keepAsked((__bridge const void *)token,{bytes,descriptor,kind==0});
 return token;
}
@interface NBBuffer : NBObject
@property(nonatomic) NmbBuffer *handle;
@property(nonatomic,strong) NBAsked *asked;   // its bytes in gAskedBytes[1] while it lives; nil: not counted
@property(nonatomic) MTLResourceOptions options;
@property(nonatomic) void *wrapped;
@property(nonatomic,strong) id<MTLHeap> parentHeap;   // the heap that made the buffer, nil otherwise
@property(nonatomic) NSUInteger heapOffset;
// A surface import's own surface object, which the runtime buffer retains until it is freed; nullptr otherwise.
@property(nonatomic) IOSurfaceRef importedSurface;
@property(nonatomic) NSUInteger surfaceLength;   // IOSurfaceGetAllocSize for newBufferWithIOSurface: (0: use runtime length)
@end
@interface NBTexture : NBObject
@property(nonatomic) NmbTexture *handle;
@property(nonatomic,strong) NBAsked *asked;   // its bytes in gAskedBytes[0] while it lives; nil: not counted
@property(nonatomic) uint32_t pvrtc;   // the PVRTC format the texture was asked for, decoded into its RGBA8 (0: none)
- (void)replacePvrtcRegion:(MTLRegion)r mipmapLevel:(NSUInteger)level slice:(NSUInteger)slice withBytes:(const void *)bytes length:(size_t)length;
@property(nonatomic) NmbTextureDescriptor descriptor;
@property(nonatomic,strong) NBBuffer *buffer;
@property(nonatomic) IOSurfaceRef surface;
@property(nonatomic) NSUInteger offset,rowBytes;
@property(nonatomic,strong) id<MTLTexture> parent;
@property(nonatomic,strong) id<MTLHeap> parentHeap;
@property(nonatomic) NSUInteger heapOffset;
@property(nonatomic) BOOL counted;   // its surface counted in use (countUse)
- (void)countUse;
@end
// The render server counts the surfaces it textures in use while the textures live (countUse).
static const bool gCountsSurfaceUse=nativeIsRenderServer();
// A no-copy import keeps its pages until the runtime frees it, which can be after the buffer object goes (a command buffer still using
// it). The owner's release (Metal's deallocator, an IOSurface's mapping) waits for that, as Metal's does: run earlier, the owner could
// unmap or reuse pages the GPU still reads or writes.
static std::atomic<uint64_t> gNoCopyAll,gNoCopyMade,gNoCopyReleased,gSurfaceImportsMade,gSurfaceImportsReleased;
static void releaseBlock(void *context,void *pointer,uint64_t length) {
 gNoCopyReleased++;
 DetailSpan timing(6,(uintptr_t)pointer,blockInvoke((__bridge id)context),true);
 void (^deallocator)(void *,NSUInteger)=(__bridge_transfer void (^)(void *,NSUInteger))context;deallocator(pointer,(NSUInteger)length);
}
static void releaseSurface(void *context,void *,uint64_t) {DetailSpan timing(7,(uintptr_t)context);gSurfaceImportsReleased++;CFRelease((IOSurfaceRef)context);}
@implementation NBBuffer {
 uint8_t _purgeCounted;   // which of gPurgeable[3] and [4] counts its bytes (0: neither)
}
- (BOOL)isAliasable {return nmb_buffer_is_aliasable(_handle);}
- (void)makeAliasable {if(!nmb_buffer_make_aliasable(_handle))NBLOG(@"native-metal: buffer makeAliasable: %@",lastError());}
- (void)dealloc {
 DetailSpan timing(4,(uintptr_t)_handle);
 if(_purgeCounted)countPurgeable(_purgeCounted,0,nmb_buffer_length(_handle));
 nmb_buffer_release(_handle);
 // A heap whose last resource went may be discarded now: the age timer runs again if the heap waits for it.
 if(_parentHeap)armPurgeAge();
}
- (BOOL)purgeHold:(BOOL)hold {if(hold)return nmb_buffer_hold(_handle);nmb_buffer_unhold(_handle);return NO;}
- (NSUInteger)length {return _surfaceLength?_surfaceLength:nmb_buffer_length(_handle);}
- (void *)contents {return nmb_buffer_contents(_handle);}
- (uint64_t)gpuAddress {return nmb_buffer_gpu_address(_handle);}
- (MTLResourceOptions)resourceOptions {return _options;}
- (MTLStorageMode)storageMode {return (MTLStorageMode)((_options&MTLResourceStorageModeMask)>>MTLResourceStorageModeShift);}
- (MTLCPUCacheMode)cpuCacheMode {return (MTLCPUCacheMode)((_options&MTLResourceCPUCacheModeMask)>>MTLResourceCPUCacheModeShift);}
- (MTLHazardTrackingMode)hazardTrackingMode {return (MTLHazardTrackingMode)((_options&MTLResourceHazardTrackingModeMask)>>MTLResourceHazardTrackingModeShift);}
- (void)didModifyRange:(NSRange)range {(void)range;}
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
 return notePurgeable(0,nmb_buffer_set_purgeable_state(_handle,state),state,[self allocatedSize],_purgeCounted,"buffer");
}
- (NSUInteger)allocatedSize {return nmb_buffer_length(_handle);}
- (IOSurfaceRef)iosurface {return _importedSurface;}
NB_RESOURCE_SPI
@end
// Reuse only an import still held by a texture/view or pending command. Weak
// values never extend a GPU allocation's lifetime. The strong buffer snapshot
// and its retained surface prevent object/address reuse during a hit. A new
// mapping, allocation identity or size needs a separate import; ordinary
// caller-owned no-copy buffers do not enter this cache.
static NSMapTable<NSValue *,NBBuffer *> *gSurfaceImports;
static std::mutex &gSurfaceImportLock=*new std::mutex;   // never destroyed (see gAskedLock)
// Core Animation makes a texture of each window surface at every frame and drops it when the frame completes; in the render server
// (WindowServer), external client swapchains (Electron, Flutter, Metal apps) cycle 2-3 IOSurfaces whose retainCount drops to 1
// between flips. Keep orphaned render-server imports across watchIdleMemory()'s 2 s idle window and prune them off ws_main_thread
// (at command-buffer completion and on watchIdleMemory()'s 2 s utility timer), while dropping all imports immediately on memory
// pressure, suspending grace while WARN/CRITICAL pressure stays raised, and keeping zero-grace immediate trim for clients and
// explicit native_bridge_metal_trim_surface_imports().
// Under gSurfaceImportLock. Never destroyed: a completion thread may still trim it while the process exits.
static auto &gHeldImports=*new SurfaceImportCache<NBBuffer *,IOSurfaceRef>;
static NSUInteger gSurfaceImportsPruned=64;     // the table size at which dead associations are next pruned
static std::atomic<bool> gImportPressureRaised{false};
static uint64_t surfaceImportGraceUs() {
 return (isRenderServer() && !gImportPressureRaised.load(std::memory_order_relaxed))?kSurfaceImportGraceUs:0;
}
// Drops (into `gone`, released by the caller outside the lock) held imports whose surface only the import still retains (immediately
// when graceUs == 0, or once orphaned for at least graceUs), or every one when `all`. Each entry retains NBBuffer.importedSurface.
static void pruneHeldImports(bool all,uint64_t graceUs,std::vector<NBBuffer *> &gone) {
 gHeldImports.prune(nowUs(),graceUs,all,[](IOSurfaceRef s){return (int64_t)CFGetRetainCount(s);},gone);
}
static void trimHeldImports(bool all,uint64_t graceUs) {
 std::vector<NBBuffer *> gone;
 {std::lock_guard<std::mutex> lock(gSurfaceImportLock);pruneHeldImports(all,graceUs,gone);}
 gone.clear();   // the imports' last frontend references go here, outside the lock
}
static void trimHeldImports(bool all) {trimHeldImports(all,surfaceImportGraceUs());}
extern "C" void native_bridge_metal_trim_surface_imports(void) {trimHeldImports(false,0);}
// The system's memory pressure events this process got, for the telemetry's PE row: [0] warnings, [1] critical ones, [2] the blocks
// the runtime gave back at them.
static std::atomic<uint64_t> gPressureEvents[3];
// Discards the buffers, textures and heaps the caller declared Volatile or Empty that nothing uses (NativeMetalPurge.rs): all of
// them for cause 0, the system's memory pressure signal, as the kernel purges volatile memory when it needs pages; for cause 1 those
// idle for idleMs. The bytes discarded. Nothing with the boot argument gpu-purge=0.
// With diag=1, a process other than the render server (whose table has the PGb and PGc rows) writes a line for each pass that
// discarded something: the pass's MiB and cause, then the process's totals (nmb_device_purge_counts): MiB discarded now, at
// pressure and by age, placed again by a NonVolatile request and by another use (a caller that used a discarded resource without
// setting it NonVolatile first), Empty answers, MiB never discardable because a pointer or address was handed out, placements again
// that failed. At most one line a pass, and the age timer passes twice an age.
extern "C" uint64_t native_bridge_metal_purge(uint32_t cause,uint64_t idleMs) {
 if(!gDevice)return 0;
 const uint64_t discarded=nmb_device_purge(gDevice,cause,idleMs);
 if(discarded && diagOn() && !isRenderServer()) {
  uint64_t pg[16]={};
  (void)nmb_device_purge_counts(gDevice,pg);
  os_log(OS_LOG_DEFAULT,"NativeAdrenoMetal purge: %lluK by %{public}s | out %lluM pressure %lluM age %lluM | again %lluM use %lluM empty %llu | "
   "pinned %lluM fail %llu",(unsigned long long)(discarded>>10),cause?"age":"pressure",(unsigned long long)(pg[9]>>20),
   (unsigned long long)(pg[1]>>20),(unsigned long long)(pg[3]>>20),(unsigned long long)(pg[5]>>20),(unsigned long long)(pg[7]>>20),
   (unsigned long long)pg[8],(unsigned long long)(pg[11]>>20),(unsigned long long)pg[15]);
 }
 return discarded;
}
extern "C" bool native_bridge_metal_purge_counts(uint64_t out[16]) {return gDevice && nmb_device_purge_counts(gDevice,out);}
// What a memory pressure event gives back: the surface imports held between frames, what the caller declared discardable (first,
// so the blocks it empties go with the rest), then the runtime's parked objects and its spare and kept empty blocks (bridge patches
// 0021 and 0034), as Metal's resource cache gives memory back. The bytes discarded. The runtime's kept empty blocks (the board's
// metal2vulkan 0013) go first, all of them, whatever their age (watchIdleMemory trims those empty for two seconds).
extern "C" uint64_t native_bridge_metal_relieve_memory(void) {
 trimHeldImports(true);
 const uint64_t discarded=native_bridge_metal_purge(0,0);
 if(gDevice){gTrimmedBlocks+=nmb_device_trim_memory(gDevice,0);gPressureEvents[2]+=nmb_device_release_kept_memory(gDevice);}
 return discarded;
}
// Pressure events are rare on a system whose GPU memory is wired (one warning in the five boots of run61's log archive, with 3.1 of
// 4.72 GiB wired), so what stays Volatile or Empty and idle for the runtime's spare block age goes by age too. The timer runs only
// while something may still go: armed by a setPurgeableState: that leaves an object Volatile or Empty, and again by a pass that
// left some. Two passes an age, so an object goes at most half an age late.
static void armPurgeAge() {
 static std::atomic<bool> armed;
 if(!gDevice || !nmb_device_purge_pending(gDevice) || armed.exchange(true))return;
 const uint64_t age=nmb_purge_age_ms();
 dispatch_after(dispatch_time(DISPATCH_TIME_NOW,(int64_t)(age/2)*(int64_t)NSEC_PER_MSEC),dispatch_get_global_queue(QOS_CLASS_UTILITY,0),^{
  armed.store(false);
  native_bridge_metal_purge(1,age);
  armPurgeAge();
 });
}
static void watchImportPressure() {
 static dispatch_once_t once;
 // The source lives as long as the process: a source whose last reference goes is taken off its event queue, and this file's
 // objects are reference counted by the compiler, so one held only by a local of the block below never delivered an event.
 static dispatch_source_t source;
 static int reclaimToken=0;
 dispatch_once(&once,^{
  (void)notify_register_dispatch("org.erhai.sm8750.gpu-reclaim",&reclaimToken,dispatch_get_global_queue(QOS_CLASS_UTILITY,0),
   ^(int){if(isRenderServer())trimHeldImports(false,0);});
  source=dispatch_source_create(DISPATCH_SOURCE_TYPE_MEMORYPRESSURE,0,
   DISPATCH_MEMORYPRESSURE_NORMAL|DISPATCH_MEMORYPRESSURE_WARN|DISPATCH_MEMORYPRESSURE_CRITICAL,dispatch_get_global_queue(QOS_CLASS_UTILITY,0));
  if(!source)return;
  // The source fires as the level changes, not while it stays raised, and the room the runtime keeps ahead of its placements came
  // back with the next frame: while the level is raised the runtime keeps none (the board's metal2vulkan 0020), until the source
  // reports the normal level again. Every block is wired guest memory here; the render server kept 547-616 MiB of empty ones.
  dispatch_source_set_event_handler(source,^{
   const uintptr_t level=dispatch_source_get_data(source);
   const bool raised=(level&(DISPATCH_MEMORYPRESSURE_WARN|DISPATCH_MEMORYPRESSURE_CRITICAL))!=0;
   gImportPressureRaised.store(raised,std::memory_order_relaxed);
   if(gDevice)(void)nmb_device_hold_back_memory(gDevice,raised);
   if(!raised)return;
   gPressureEvents[level&DISPATCH_MEMORYPRESSURE_CRITICAL?1:0]++;
   native_bridge_metal_relieve_memory();
  });
  dispatch_activate(source);
 });
}
// The runtime's kept empty memory blocks that have stayed empty for two seconds go, every two seconds, and all of them on memory
// pressure (native_bridge_metal_relieve_memory): it keeps the last empty block of each memory pool for its next placements however
// long it stays empty (its own aging, bridge patch 0034, lets only the blocks beyond one a pool go), and on this guest every block is
// wired memory -- the render server held 72-136 MiB of them at the home screen, a wallpaper or widget renderer its own. A pool whose
// placements come each frame refills its kept block within the frame, so only blocks no frame asked for in two seconds go. (Waiting
// for the process to commit nothing for two seconds never trimmed the render server: the home screen's clock keeps it drawing.) The
// timer is a static for the reason the pressure source is (a source whose last reference goes never fires again).
static void watchIdleMemory() {
 static dispatch_once_t once;
 static dispatch_source_t timer;
 dispatch_once(&once,^{
  timer=dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER,0,0,dispatch_get_global_queue(QOS_CLASS_UTILITY,0));
  if(!timer)return;
  dispatch_source_set_timer(timer,dispatch_time(DISPATCH_TIME_NOW,2*NSEC_PER_SEC),2*NSEC_PER_SEC,250*NSEC_PER_MSEC);
  dispatch_source_set_event_handler(timer,^{
   if(gDevice)gTrimmedBlocks+=nmb_device_trim_memory(gDevice,2000);
   if(isRenderServer())trimHeldImports(false);
  });
  dispatch_activate(timer);
 });
}
// The entry records the surface object the import itself retains, never the caller's: a hit may come with another object for the same
// surface, which nothing here retains, and a later prune read its retain count after the caller freed it (backboardd died on the isa
// authentication inside CFGetRetainCount, called from pruneHeldImports at a command buffer's completion).
static void holdImport(uint64_t identity,uint64_t address,uint64_t bytes,NBBuffer *buffer,std::vector<NBBuffer *> &gone) {
 if(!isRenderServer())pruneHeldImports(false,0,gone);
 gHeldImports.touch({identity,address,bytes},buffer,buffer.importedSurface,gone);
}
static bool validateIOSurfaceBacking(IOSurfaceRef surface,void **outBase,size_t *outAlloc,size_t *outBytes) {
 if(!surface)return false;
 void *base=IOSurfaceGetBaseAddress(surface);const size_t page=(size_t)getpagesize(),allocation=IOSurfaceGetAllocSize(surface);
 if(!page || (page&(page-1)) || !base || ((uintptr_t)base&(page-1)) || !allocation || allocation>SIZE_MAX-(page-1))return false;
 if(outBase)*outBase=base;
 if(outAlloc)*outAlloc=allocation;
 if(outBytes)*outBytes=(allocation+page-1)&~(page-1);
 return true;
}
static NBBuffer *surfaceBuffer(IOSurfaceRef surface,void *base,size_t bytes) {
 struct Key {uint64_t identity,address,bytes;};
 const Key value={IOSurfaceGetID(surface),(uintptr_t)base,bytes};
 NSValue *key=value.identity?[NSValue valueWithBytes:&value objCType:@encode(Key)]:nil;
 watchImportPressure();
 for(int attempt=0;attempt<2;++attempt) {
  std::vector<NBBuffer *> gone;   // declared before the lock: released after it
  {
   std::lock_guard<std::mutex> lock(gSurfaceImportLock);
   if(!gSurfaceImports)gSurfaceImports=[NSMapTable strongToWeakObjectsMapTable];
   NBBuffer *buffer=key?[gSurfaceImports objectForKey:key]:nil;
   if(buffer){if(key)holdImport(value.identity,value.address,value.bytes,buffer,gone);return buffer;}
   // The surface keeps its CPU mapping (the imported pages) until the import is freed.
   NmbBuffer *handle=nmb_buffer_new_no_copy_releasing(gDevice,base,bytes,MTLResourceStorageModeShared,releaseSurface,(void *)CFRetain(surface));
   if(handle) {
    gSurfaceImportsMade++;buffer=[NBBuffer new];buffer.handle=handle;buffer.options=MTLResourceStorageModeShared;buffer.importedSurface=surface;
    if(key) {
     // Associations whose import is gone are pruned whenever the table has doubled since the last pruning; a live one is never evicted.
     if(gSurfaceImports.count>=gSurfaceImportsPruned) {
      for(NSValue *old in gSurfaceImports.keyEnumerator.allObjects)
       if(![gSurfaceImports objectForKey:old])[gSurfaceImports removeObjectForKey:old];
      gSurfaceImportsPruned=MAX(gSurfaceImports.count*2,(NSUInteger)64);
     }
     [gSurfaceImports setObject:buffer forKey:key];
     holdImport(value.identity,value.address,value.bytes,buffer,gone);
    }
    return buffer;
   }
   CFRelease(surface);
   if(attempt==0 && isRenderServer())pruneHeldImports(false,0,gone);
   else{NBLOG(@"native-metal: surface import refused: %@",lastError());return nil;}
  }
  gone.clear();   // release reclaimed orphaned imports outside gSurfaceImportLock before retrying once
 }
 return nil;
}
// PVRTC (PowerVR's compressed formats, MTLPixelFormatPVRTC_* 160-167) has no Vulkan format on Adreno, and metal2vulkan keeps such a
// texture's blocks for copies only: every command that samples it is refused (GFXBench's T-Rex drew nothing, half its command
// buffers refused). So a PVRTC texture is made RGBA8 (sRGB for the sRGB formats), still answers its own pixelFormat, and its blocks
// are decoded on the CPU as they are written: replaceRegion, and a copy from a buffer, which is done as the copy is encoded. The
// decoder is PVRTC1's: a block (8 bytes, 4 x 4 texels at 4 bits, 8 x 4 at 2) is a modulation word and a colour word with two
// colours, A (bits 15-1) and B (bits 31-16), each opaque (RGB 5:5:4 or 5:5:5) or translucent (ARGB 3:4:4:3 or 3:4:4:4); every
// texel blends the A and B images, each interpolated bilinearly between the four block centres around it (wrapping at the edges),
// by its modulation value. A level's blocks lie in Morton order, the y bit lowest. The 2-bit format's interpolated modulation
// mode is approximated (the texels it stores, their neighbours' mean between).
static bool isPvrtc(uint64_t format) {return format>=160 && format<=167;}
static uint64_t pvrtcCarrier(uint64_t format) {return (format&1)?71 /* RGBA8Unorm_sRGB */:70 /* RGBA8Unorm */;}
struct PvrtcColor {float r,g,b,a;};
static int pvrtc45(int v) {return (v<<1)|(v>>3);}
static int pvrtc35(int v) {return (v<<2)|(v>>1);}
static PvrtcColor pvrtcColor(uint32_t word,bool b) {
 const uint32_t w=b?word>>16:word&0xffff;
 int r,g,bl,a;
 if(w&0x8000) {
  r=(w>>10)&31;g=(w>>5)&31;bl=b?(int)(w&31):pvrtc45((w>>1)&15);a=15;
 } else {
  r=pvrtc45((w>>8)&15);g=pvrtc45((w>>4)&15);bl=b?pvrtc45(w&15):pvrtc35((w>>1)&7);a=((w>>12)&7)<<1;
 }
 return {r/31.0f,g/31.0f,bl/31.0f,a/15.0f};
}
static uint32_t pvrtcMorton(uint32_t x,uint32_t y,uint32_t across,uint32_t down) {
 const uint32_t smaller=std::min(across,down);
 uint32_t index=0,shift=0;
 for(uint32_t bit=1;bit<smaller;bit<<=1){if(y&bit)index|=1u<<shift;shift++;if(x&bit)index|=1u<<shift;shift++;}
 if(across>down)index|=(x/smaller)<<shift;else if(down>across)index|=(y/smaller)<<shift;
 return index;
}
// Decodes a level of width x height texels from `length` bytes of blocks into RGBA8 rows of width * 4 bytes.
static void pvrtcDecode(const uint8_t *data,size_t length,uint32_t width,uint32_t height,bool twoBit,bool alpha,uint8_t *out) {
 const int bw=twoBit?8:4,bh=4;
 uint32_t across=1,down=1;
 while(across*bw<width)across<<=1;
 while(down*bh<height)down<<=1;
 std::vector<PvrtcColor> colorA(across*down),colorB(across*down);
 std::vector<uint32_t> modulation(across*down),mode(across*down);
 for(uint32_t y=0;y<down;y++)for(uint32_t x=0;x<across;x++) {
  const size_t at=(size_t)pvrtcMorton(x,y,across,down)*8;uint32_t m=0,c=0;
  if(at+8<=length){memcpy(&m,data+at,4);memcpy(&c,data+at+4,4);}
  const size_t i=y*across+x;modulation[i]=m;mode[i]=c&1;colorA[i]=pvrtcColor(c,false);colorB[i]=pvrtcColor(c,true);
 }
 static const int fourBit[2][4]={{0,3,5,8},{0,4,4,8}};
 for(uint32_t y=0;y<height;y++)for(uint32_t x=0;x<width;x++) {
  // The four block centres around the texel, and its weights between them.
  const int px=(int)x-bw/2,py=(int)y-bh/2;
  const int x0=px>=0?px/bw:-((bw-1-px)/bw),y0=py>=0?py/bh:-((bh-1-py)/bh);
  const float fx=(float)(px-x0*bw)/bw,fy=(float)(py-y0*bh)/bh;
  auto at=[&](int bx,int by){return (size_t)(((by%(int)down)+(int)down)%(int)down)*across+(size_t)(((bx%(int)across)+(int)across)%(int)across);};
  const size_t p=at(x0,y0),q=at(x0+1,y0),r=at(x0,y0+1),t=at(x0+1,y0+1);
  auto blend=[&](const std::vector<PvrtcColor> &c){
   PvrtcColor o;
   o.r=(c[p].r*(1-fx)+c[q].r*fx)*(1-fy)+(c[r].r*(1-fx)+c[t].r*fx)*fy;
   o.g=(c[p].g*(1-fx)+c[q].g*fx)*(1-fy)+(c[r].g*(1-fx)+c[t].g*fx)*fy;
   o.b=(c[p].b*(1-fx)+c[q].b*fx)*(1-fy)+(c[r].b*(1-fx)+c[t].b*fx)*fy;
   o.a=(c[p].a*(1-fx)+c[q].a*fx)*(1-fy)+(c[r].a*(1-fx)+c[t].a*fx)*fy;
   return o;};
  const PvrtcColor a=blend(colorA),b=blend(colorB);
  // The texel's own block: its modulation.
  const size_t own=(size_t)(y/bh)%down*across+(size_t)(x/bw)%across;
  const uint32_t m=modulation[own],tx=x%bw,ty=y%bh;
  int weight=0;bool punch=false;
  if(!twoBit) {
   const int v=(int)((m>>(2*(ty*4+tx)))&3);weight=fourBit[mode[own]][v];punch=mode[own] && v==2;
  } else if(!mode[own]) {
   weight=((m>>(ty*8+tx))&1)?8:0;
  } else {
   auto stored=[&](uint32_t sx){return fourBit[0][(m>>(2*((ty*8+sx)/2)))&3];};
   weight=((tx+ty)&1)?(stored((tx+7)%8)+stored((tx+1)%8))/2:stored(tx);
  }
  const float w=weight/8.0f;
  uint8_t *o=out+((size_t)y*width+x)*4;
  o[0]=(uint8_t)lrintf((a.r+(b.r-a.r)*w)*255.0f);o[1]=(uint8_t)lrintf((a.g+(b.g-a.g)*w)*255.0f);
  o[2]=(uint8_t)lrintf((a.b+(b.b-a.b)*w)*255.0f);
  o[3]=!alpha?255:punch?0:(uint8_t)lrintf((a.a+(b.a-a.a)*w)*255.0f);
 }
}
static size_t pvrtcLevelBytes(uint32_t width,uint32_t height,bool twoBit) {
 uint32_t across=1,down=1;
 while(across*(twoBit?8u:4u)<width)across<<=1;
 while(down*4u<height)down<<=1;
 return (size_t)across*down*8;
}
// All clients use one sample by default. The override also allows host qualification.
static bool singleSample() {
 static const bool enabled=[] {
  if(const char *value=getenv("NATIVE_METAL_SINGLE_SAMPLE"))return strcmp(value,"0")!=0;
  return true;
 }();
 return enabled;
}
static uint64_t packedSwizzle(MTLTextureSwizzleChannels s) {
 return (1ull<<32)|(uint64_t)s.red|((uint64_t)s.green<<8)|((uint64_t)s.blue<<16)|((uint64_t)s.alpha<<24);
}
static bool textureDescriptor(MTLTextureDescriptor *d,NmbTextureDescriptor *out) {
 if(!d)return false;
 *out={(uint64_t)d.textureType,(uint64_t)d.pixelFormat,d.width,d.height,d.depth,d.mipmapLevelCount,d.sampleCount,d.arrayLength,(uint64_t)d.usage,(uint64_t)d.resourceOptions,
       textureRotation(d),textureFlag(d,"framebufferOnly"),textureFlag(d,"isDrawable"),packedSwizzle(d.swizzle),(uint64_t)d.allowGPUOptimizedContents,0,0};
 if(singleSample() && out->samples>1) {
  out->samples=1;
  if(out->type==MTLTextureType2DMultisample)out->type=MTLTextureType2D;
  if(out->type==MTLTextureType2DMultisampleArray)out->type=MTLTextureType2DArray;
  // A preserved attachment may be copied to its resolve target after the pass.
  if((out->options&MTLResourceStorageModeMask)==MTLResourceStorageModeMemoryless)
   out->options=(out->options&~MTLResourceStorageModeMask)|MTLResourceStorageModePrivate;
 }
 if(isPvrtc(out->format)) {
  static std::atomic<bool> told;
  if(!told.exchange(true)){const char *note="native-metal: PVRTC textures are made RGBA8 and decoded on the CPU\n";(void)!write(2,note,strlen(note));}
  out->format=pvrtcCarrier(out->format);out->usage|=MTLTextureUsageShaderRead;
 }
 return true;
}
@implementation NBTexture {
 uint8_t _purgeCounted;   // as NBBuffer's
}
- (BOOL)purgeHold:(BOOL)hold {if(hold)return nmb_texture_hold(_handle);nmb_texture_unhold(_handle);return NO;}
- (NSUInteger)allocatedSize {return nmb_texture_allocated_size(_handle);}
- (BOOL)isAliasable {return nmb_texture_is_aliasable(_handle);}
- (void)makeAliasable {if(!nmb_texture_make_aliasable(_handle))NBLOG(@"native-metal: texture makeAliasable: %@",lastError());}
- (MTLTextureSwizzleChannels)swizzle {
 const uint64_t s=_descriptor.swizzle;
 return MTLTextureSwizzleChannelsMake((MTLTextureSwizzle)(s&255),(MTLTextureSwizzle)((s>>8)&255),(MTLTextureSwizzle)((s>>16)&255),(MTLTextureSwizzle)((s>>24)&255));
}
- (void)dealloc {
 DetailSpan timing(5,(uintptr_t)_handle);
 if(_purgeCounted)countPurgeable(_purgeCounted,0,nmb_texture_allocated_size(_handle));
 nmb_texture_release(_handle);if(_surface){if(_counted)IOSurfaceDecrementUseCount(_surface);CFRelease(_surface);}
 // What it was made of (a viewed texture, a buffer, a heap) may be discarded now: the age timer runs again if that waits for it.
 if(_parent || _parentHeap || _buffer)armPurgeAge();
}
- (void)countUse {if(_surface && !_counted && gCountsSurfaceUse && !(kMacOS && isRenderServer())){IOSurfaceIncrementUseCount(_surface);_counted=YES;}}
- (MTLTextureType)textureType {return (MTLTextureType)_descriptor.type;}
// The word an argument buffer holds for the texture (MTLArgumentEncoder writes the same); a view has its own.
- (MTLResourceID)gpuResourceID {MTLResourceID id_;id_._impl=nmb_texture_resource_id(_handle);return id_;}
- (MTLPixelFormat)pixelFormat {return (MTLPixelFormat)(_pvrtc?_pvrtc:_descriptor.format);}
- (NSUInteger)width {return _descriptor.width;}
- (NSUInteger)height {return _descriptor.height;}
- (NSUInteger)depth {return _descriptor.depth;}
- (NSUInteger)mipmapLevelCount {return _descriptor.levels;}
- (NSUInteger)sampleCount {return _descriptor.samples;}
- (NSUInteger)arrayLength {return _descriptor.array_length;}
- (MTLTextureUsage)usage {return (MTLTextureUsage)_descriptor.usage;}
- (MTLResourceOptions)resourceOptions {return (MTLResourceOptions)_descriptor.options;}
- (MTLHazardTrackingMode)hazardTrackingMode {return (MTLHazardTrackingMode)((_descriptor.options&MTLResourceHazardTrackingModeMask)>>MTLResourceHazardTrackingModeShift);}
- (MTLStorageMode)storageMode {return (MTLStorageMode)((_descriptor.options&MTLResourceStorageModeMask)>>MTLResourceStorageModeShift);}
- (MTLCPUCacheMode)cpuCacheMode {return (MTLCPUCacheMode)((_descriptor.options&MTLResourceCPUCacheModeMask)>>MTLResourceCPUCacheModeShift);}
- (BOOL)isFramebufferOnly {return _descriptor.framebuffer_only!=0;}
- (BOOL)isDrawable {return _descriptor.is_drawable!=0;}
- (BOOL)allowGPUOptimizedContents {return _descriptor.allow_gpu_optimized_contents!=0;}
- (IOSurfaceRef)iosurface {return _surface;}
- (NSUInteger)iosurfacePlane {return 0;}
- (id<MTLBuffer>)buffer {return _surface?nil:(id<MTLBuffer>)_buffer;}
- (NSUInteger)bufferOffset {return _offset;}
- (NSUInteger)bufferBytesPerRow {return _rowBytes;}
- (id<MTLTexture>)parentTexture {return _parent;}
- (NSUInteger)parentRelativeLevel {return _descriptor.parent_relative_level;}
- (NSUInteger)parentRelativeSlice {return _descriptor.parent_relative_slice;}
- (id<MTLResource>)rootResource {return (id<MTLResource>)_parent ?: (id<MTLResource>)[self buffer];}
- (NSUInteger)rotation {return _descriptor.rotation;}
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
 return notePurgeable(1,nmb_texture_set_purgeable_state(_handle,state),state,[self allocatedSize],_purgeCounted,"texture");
}
NB_RESOURCE_SPI
- (id<MTLTexture>)view:(NmbTexture *)handle {
 if(!handle){NBLOG(@"native-metal: texture view refused: %@",lastError());return nil;}
 NBTexture *view=[NBTexture new];view.handle=handle;NmbTextureDescriptor descriptor;nmb_texture_describe(handle,&descriptor);view.descriptor=descriptor;
 view.parent=(id<MTLTexture>)self;view.buffer=_buffer;view.offset=_offset;view.rowBytes=_rowBytes;
 if(_surface){view.surface=(IOSurfaceRef)CFRetain(_surface);[view countUse];}
 return (id<MTLTexture>)view;
}
- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)format {
 if(isPvrtc(format))format=(MTLPixelFormat)pvrtcCarrier(format);
 return [self view:nmb_texture_new_view(_handle,format,0,nullptr,nullptr,true)];
}
- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)format textureType:(MTLTextureType)type levels:(NSRange)levels slices:(NSRange)slices {
 if(isPvrtc(format))format=(MTLPixelFormat)pvrtcCarrier(format);
 const uint64_t l[2]={levels.location,levels.length},s[2]={slices.location,slices.length};
 return [self view:nmb_texture_new_view(_handle,format,type,l,s,false)];
}
- (id<MTLTexture>)newTextureViewWithPixelFormat:(MTLPixelFormat)format textureType:(MTLTextureType)type levels:(NSRange)levels slices:(NSRange)slices swizzle:(MTLTextureSwizzleChannels)swizzle {
 if(isPvrtc(format))format=(MTLPixelFormat)pvrtcCarrier(format);
 const uint64_t l[2]={levels.location,levels.length},r[2]={slices.location,slices.length};
 return [self view:nmb_texture_new_view_swizzle(_handle,format,type,l,r,packedSwizzle(swizzle))];
}
- (id<MTLTexture>)newTextureViewWithDescriptor:(MTLTextureViewDescriptor *)d API_AVAILABLE(macos(26.0),ios(26.0)) {
 if(!d)return nil;
 return [self newTextureViewWithPixelFormat:d.pixelFormat textureType:d.textureType levels:d.levelRange slices:d.sliceRange swizzle:d.swizzle];
}
- (void)replaceRegion:(MTLRegion)r mipmapLevel:(NSUInteger)level slice:(NSUInteger)slice withBytes:(const void *)bytes bytesPerRow:(NSUInteger)row bytesPerImage:(NSUInteger)image {
 const uint64_t region[6]={r.origin.x,r.origin.y,r.origin.z,r.size.width,r.size.height,r.size.depth};
 const uint64_t length=(r.size.depth>1?image*(r.size.depth-1):0)+row*r.size.height;
 if(gLogTextures && textureLogTurn())
  GLOG(@"native-metal: texture-log %llu replaceRegion origin %lu,%lu size %lux%lu level %lu slice %lu rows %lu | texture %llux%llu fmt %llu "
        @"options %llx surface %u",(unsigned long long)gTexturesLogged.load(),(unsigned long)r.origin.x,(unsigned long)r.origin.y,
        (unsigned long)r.size.width,(unsigned long)r.size.height,(unsigned long)level,(unsigned long)slice,(unsigned long)row,
        (unsigned long long)_descriptor.width,(unsigned long long)_descriptor.height,(unsigned long long)_descriptor.format,
        (unsigned long long)_descriptor.options,_surface?IOSurfaceGetID(_surface):0u);
 if(_pvrtc) {   // PVRTC blocks: decoded into the RGBA8 texture (the region taken as a whole level of its size)
  [self replacePvrtcRegion:r mipmapLevel:level slice:slice withBytes:bytes length:pvrtcLevelBytes((uint32_t)r.size.width,(uint32_t)r.size.height,
   _pvrtc==160 || _pvrtc==161 || _pvrtc==164 || _pvrtc==165)];
  return;
 }
 if(!nmb_texture_replace(_handle,region,level,slice,bytes,row,image,length))NBLOG(@"native-metal: replaceRegion refused: %@",lastError());
}
- (void)replacePvrtcRegion:(MTLRegion)r mipmapLevel:(NSUInteger)level slice:(NSUInteger)slice withBytes:(const void *)bytes length:(size_t)length {
 const bool twoBit=_pvrtc==160 || _pvrtc==161 || _pvrtc==164 || _pvrtc==165,alpha=_pvrtc>=164;
 const uint32_t width=(uint32_t)r.size.width,height=(uint32_t)r.size.height;
 if(!bytes || !width || !height)return;
 std::vector<uint8_t> rgba((size_t)width*height*4);
 pvrtcDecode((const uint8_t *)bytes,length,width,height,twoBit,alpha,rgba.data());
 const uint64_t region[6]={r.origin.x,r.origin.y,r.origin.z,width,height,1};
 if(!nmb_texture_replace(_handle,region,level,slice,rgba.data(),(uint64_t)width*4,(uint64_t)width*4*height,rgba.size()))
  NBLOG(@"native-metal: PVRTC replaceRegion refused: %@",lastError());
}
- (void)replaceRegion:(MTLRegion)r mipmapLevel:(NSUInteger)level withBytes:(const void *)bytes bytesPerRow:(NSUInteger)row {
 [self replaceRegion:r mipmapLevel:level slice:0 withBytes:bytes bytesPerRow:row bytesPerImage:row*r.size.height];
}
- (void)getBytes:(void *)bytes bytesPerRow:(NSUInteger)row bytesPerImage:(NSUInteger)image fromRegion:(MTLRegion)r mipmapLevel:(NSUInteger)level slice:(NSUInteger)slice {
 const uint64_t region[6]={r.origin.x,r.origin.y,r.origin.z,r.size.width,r.size.height,r.size.depth};
 const uint64_t length=(r.size.depth>1?image*(r.size.depth-1):0)+row*r.size.height;
 if(!nmb_texture_get_bytes(_handle,bytes,row,image,length,region,level,slice))NBLOG(@"native-metal: getBytes refused: %@",lastError());
}
- (void)getBytes:(void *)bytes bytesPerRow:(NSUInteger)row fromRegion:(MTLRegion)r mipmapLevel:(NSUInteger)level {
 [self getBytes:bytes bytesPerRow:row bytesPerImage:row*r.size.height fromRegion:r mipmapLevel:level slice:0];
}
@end
// A command can use many independent imports/views of one IOSurface. Their
// owners keep the mapping live through this phase. Maintain each exact CPU
// range once; no address identity or decision is carried into another phase
// or command, and distinct/partially overlapping ranges retain their calls.
// iPadOS 27's sys_dcache_flush is a barrier alone (dsb ish; ret): the call did no maintenance, while finding each surface's base address
// (IOSurfaceGetBaseAddress maps it into the task the first time) and sorting the ranges cost CPU on every commit and completion. The
// kernel keeps imports right without it: read-only ones are mapped coherent, GPU-written ones are cleaned and invalidated when mapped and
// unmapped, and write-combined surfaces hold no line at all.
#if (defined(__IPHONE_OS_VERSION_MIN_REQUIRED) && __IPHONE_OS_VERSION_MIN_REQUIRED >= 270000) || \
    (TARGET_OS_OSX && defined(__MAC_OS_X_VERSION_MIN_REQUIRED) && __MAC_OS_X_VERSION_MIN_REQUIRED >= 270000)
static constexpr bool kSurfaceFlush=false;
#else
static constexpr bool kSurfaceFlush=true;
#endif
// Diagnostic: while /private/var/ngpu/debug/no-surface-flush exists when the process starts, no surface is flushed here either.
static const bool gSkipSurfaceFlush=access("/private/var/ngpu/debug/no-surface-flush",F_OK)==0;
static uint64_t flushSurfaces(NSMutableSet *surfaces) {
 if(!kSurfaceFlush || !surfaces.count || gSkipSurfaceFlush)return 0;
 std::vector<std::pair<uintptr_t,size_t>> ranges;
 ranges.reserve(surfaces.count);
 for(NBTexture *texture in surfaces)if(texture.surface)
  ranges.emplace_back(reinterpret_cast<uintptr_t>(IOSurfaceGetBaseAddress(texture.surface)),IOSurfaceGetAllocSize(texture.surface));
 std::sort(ranges.begin(),ranges.end());
 const auto last=std::unique(ranges.begin(),ranges.end());
 gSurfaceFlushDuplicates+=(uint64_t)(ranges.end()-last);
 uint64_t flushed=0;
 for(auto it=ranges.begin();it!=last;++it) {
  const uint64_t began=nowUs();
  sys_dcache_flush(reinterpret_cast<void *>(it->first),it->second);
  gSurfaceFlushBytes+=it->second;gTimeSurfaceFlush.add(began);flushed+=it->second;
 }
 return flushed;
}
static NBTexture *textureOnBuffer(NBBuffer *buffer,MTLTextureDescriptor *d,NSUInteger offset,NSUInteger row,bool surface) {
 NmbTextureDescriptor descriptor;if(!buffer || !textureDescriptor(d,&descriptor))return nil;
 NmbTexture *handle=nmb_texture_new_on_buffer(buffer.handle,&descriptor,offset,row,surface);
 if(!handle){NBLOG(@"native-metal: texture over buffer refused: %@",lastError());return nil;}
 NBTexture *texture=[NBTexture new];texture.handle=handle;nmb_texture_describe(handle,&descriptor);texture.descriptor=descriptor;
 texture.buffer=buffer;texture.offset=offset;texture.rowBytes=row;return texture;
}
// myron: a two-plane extended-range surface ('b3a8', RGB10A8_2P_XR10) whose planes report no row bytes. IOSurfaceGetBytesPerRowOfPlane
// answers 0 for it on these ports, so the texture used to be refused (step 3) and its layer left undrawn (Data A Live bb43, same SoC, the
// App Library there). Its allocation is two linear planes, rows aligned to 64 bytes, one after the other: {offset0, row0, offset1, row1},
// or false when the surface reports its rows itself or the computed planes do not fit the allocation.
static bool b3a8Planes(IOSurfaceRef surface,size_t allocation,size_t planes[4]) {
 if(!surface || IOSurfaceGetPixelFormat(surface)!=0x62336138 || IOSurfaceGetPlaneCount(surface)!=2)return false;
 if(IOSurfaceGetBytesPerRowOfPlane(surface,0) && IOSurfaceGetBytesPerRowOfPlane(surface,1))return false;
 const size_t w=IOSurfaceGetWidth(surface),h=IOSurfaceGetHeight(surface);
 const size_t row0=(w*4+63)&~(size_t)63,row1=(w+63)&~(size_t)63;
 if(!w || !h || row0*h+row1*h>allocation)return false;
 planes[0]=0;planes[1]=row0;planes[2]=row0*h;planes[3]=row1;
 static std::atomic<int> told{0};
 if(told.fetch_add(1)<8)GLOG(@"native-metal: b3a8 %lux%lu planes computed (row %lu at 0, row %lu at %lu; %lu of %lu bytes)",(unsigned long)w,
  (unsigned long)h,(unsigned long)row0,(unsigned long)row1,(unsigned long)(row0*h),(unsigned long)(row0*h+row1*h),(unsigned long)allocation);
 gSurfaceB3a8++;
 return true;
}
// Each explicitly described plane uses planar layout, including plane 0 of a one-plane BGRA surface.
static NBTexture *textureOnSurface(NBBuffer *buffer,MTLTextureDescriptor *d,IOSurfaceRef surface,NSUInteger planes,NSUInteger plane,NSUInteger offset,NSUInteger row) {
 NmbTextureDescriptor descriptor;if(!buffer || !textureDescriptor(d,&descriptor))return nil;
 // macOS: the runtime converts a two-plane YCbCr texture on the CPU at every encoder that uses it (planes to staging, then a dispatch):
 // WindowServer's 4096x2160 wallpaper frames took the guest into jetsam. Above 1 Mpx such a texture is refused here unless it is read
 // in place; the 8-bit formats were converted once per surface contents before this (convertedYCbCrTexture).
 if(planes>=2 && kMacOS && d.pixelFormat>=500 && d.pixelFormat<600 && (uint64_t)d.width*d.height>1024*1024 &&
    !(ycbcrPlanesInPlace() && plane==0 && (d.pixelFormat==500 || d.pixelFormat==505 ||
    d.pixelFormat==540 || d.pixelFormat==543))){
  static std::atomic<unsigned> refusals;   // the server asks again at every frame
  if(refusals++<4)NBLOG(@"native-metal: surface texture refused: %lux%lu YCbCr format %lu converts on the CPU",(unsigned long)d.width,(unsigned long)d.height,(unsigned long)d.pixelFormat);
  return nil;}
 uint64_t chromaOffset=0,chromaRow=0;
 if(planes>=2) {
  const uint64_t base=(uintptr_t)IOSurfaceGetBaseAddress(surface),chroma=(uintptr_t)IOSurfaceGetBaseAddressOfPlane(surface,1);
  chromaOffset=chroma>=base?chroma-base:0;
  chromaRow=IOSurfaceGetBytesPerRowOfPlane(surface,1);
  size_t computed[4];   // myron: a 'b3a8' surface without plane rows
  if(!chromaRow && b3a8Planes(surface,IOSurfaceGetAllocSize(surface),computed)){chromaOffset=computed[2];chromaRow=computed[3];}
 }
 NmbTexture *handle=nmb_texture_new_on_surface(buffer.handle,&descriptor,offset,row,IOSurfaceGetPixelFormat(surface),plane,
  IOSurfaceGetWidth(surface),IOSurfaceGetHeight(surface),chromaOffset,chromaRow);
 if(!handle){NBLOG(@"native-metal: texture over surface refused: %@",lastError());return nil;}
 NBTexture *texture=[NBTexture new];texture.handle=handle;nmb_texture_describe(handle,&descriptor);texture.descriptor=descriptor;
 texture.buffer=buffer;texture.offset=offset;texture.rowBytes=row;return texture;
}
// Textures over host pages whose rows or offset are not whole 64-byte steps, which no linear image of this GPU lays out (fd6_layout: a
// linear pitch of 64 bytes): the runtime keeps them as shadows and copies their bytes in. Count, bytes, and the largest one's size and
// caller, for the telemetry's TB row.
static std::mutex &gUnalignedLock=*new std::mutex;   // never destroyed (see gAskedLock)
static uint64_t gUnalignedCount,gUnalignedBytes,gUnalignedLargest,gUnalignedCaller;
static uint32_t gUnalignedSize[3];
static char gUnalignedImage[24];
static void noteUnalignedTexture(MTLTextureDescriptor *d,NSUInteger offset,NSUInteger row,const void *caller) {
 if(!(row%64) && !(offset%64))return;
 const uint64_t bytes=(uint64_t)row*d.height*(d.depth?d.depth:1);
 std::lock_guard<std::mutex> lock(gUnalignedLock);
 gUnalignedCount++;gUnalignedBytes+=bytes;
 if(bytes<=gUnalignedLargest)return;
 gUnalignedLargest=bytes;gUnalignedSize[0]=(uint32_t)d.width;gUnalignedSize[1]=(uint32_t)d.height;gUnalignedSize[2]=(uint32_t)row;
 Dl_info info={};
 if(dladdr(caller,&info) && info.dli_fbase) {
  gUnalignedCaller=(uint64_t)caller-(uint64_t)info.dli_fbase;
  const char *name=info.dli_fname?strrchr(info.dli_fname,'/'):nullptr;
  strlcpy(gUnalignedImage,name?name+1:(info.dli_fname?info.dli_fname:"?"),sizeof gUnalignedImage);
 } else {gUnalignedCaller=(uint64_t)caller;gUnalignedImage[0]=0;}
}
@implementation NBBuffer (Textures)
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)d offset:(NSUInteger)offset bytesPerRow:(NSUInteger)row {
 if(self.wrapped)noteUnalignedTexture(d,offset,row,__builtin_return_address(0));
 NBTexture *texture=textureOnBuffer(self,d,offset,row,false);
 if(gLogTextures && self.wrapped)logTexture("no-copy",d,nullptr,0,self.wrapped,offset,row,texture!=nil);
 return (id<MTLTexture>)texture;
}
- (id<MTLTexture>)newLinearTextureWithDescriptor:(MTLTextureDescriptor *)d offset:(NSUInteger)offset bytesPerRow:(NSUInteger)row bytesPerImage:(NSUInteger)image {
 NmbTextureDescriptor descriptor;if(!textureDescriptor(d,&descriptor))return nil;
 NmbTexture *handle=nmb_texture_new_linear(self.handle,&descriptor,offset,row,image);
 if(!handle){NBLOG(@"native-metal: linear texture refused: %@",lastError());return nil;}
 NBTexture *texture=[NBTexture new];texture.handle=handle;nmb_texture_describe(handle,&descriptor);texture.descriptor=descriptor;
 texture.buffer=self;texture.offset=offset;texture.rowBytes=row;return (id<MTLTexture>)texture;
}
@end

// ---- libraries, functions, states ----
// An argument encoder over the runtime's, or nil with the reason logged (defined with NBArgumentEncoder).
static id<MTLArgumentEncoder> argumentEncoder(NmbArgumentEncoder *handle,const char *what);
@interface NBLibrary : NBObject
@property(nonatomic) NmbLibrary *handle;
@property(nonatomic,strong) id storage;          // what keeps the metallib's bytes mapped: its functions' bitcode, for stitching
@property(nonatomic) const uint8_t *bytes;
@property(nonatomic) size_t length;
@property(nonatomic,strong) NSMutableDictionary<NSString *,NSDictionary *> *functionConstants;
- (id<MTLFunction>)nb_newFunctionWithName:(NSString *)name constantValues:(MTLFunctionConstantValues *)values zeroRest:(BOOL)zeroRest
                                    error:(NSError **)error;
@end
@interface NBFunction : NBObject
@property(nonatomic) NmbFunction *handle;
@property(nonatomic,copy) NSString *sourceName;
@property(nonatomic,copy) NSString *name;
@property(nonatomic) MTLFunctionType functionType;
@property(nonatomic) std::string constantsText;   // name:type:hex of each constant value it was specialized with (the journal's)
@property(nonatomic,strong) NBLibrary *library;      // where it came from (stitching reads its bitcode), and the values it was
@property(nonatomic,strong) NSData *bitCodeHashData;
@property(nonatomic,strong) MTLFunctionConstantValues *constantValues;   // specialized with (nil: none), for the zero-rest rebuild of a refused pipeline
@property(nonatomic,strong) NSDictionary *constantsDictionary;
@property(nonatomic,strong) id nbReturnType;          // its reflection (function reflection below): made once, the same objects after
@property(nonatomic,strong) NSArray *nbArguments;
@property(nonatomic) BOOL nbReflected;
@end
static NSDictionary *reflectionJSON(NmbReflection *reflection,const char *what,bool release=true);
@interface NBFunctionConstant : MTLFunctionConstant
@property(nonatomic,copy) NSString *name;
@property(nonatomic) MTLDataType type;
@property(nonatomic) NSUInteger index;
@property(nonatomic) BOOL required;
@end
@implementation NBFunctionConstant
@synthesize name=_name,type=_type,index=_index,required=_required;
@end
static NSDictionary *functionConstantsDictionary(NmbFunction *handle) {
 NSDictionary *json=reflectionJSON(nmb_function_constants(handle),"function constants");
 if(!json)return nil;
 NSMutableDictionary *constants=[NSMutableDictionary new];
 for(NSDictionary *item in json[@"constants"]) {
  NBFunctionConstant *constant=[NBFunctionConstant new];
  constant.name=item[@"name"];constant.type=(MTLDataType)[item[@"type"] unsignedIntegerValue];
  constant.index=[item[@"index"] unsignedIntegerValue];constant.required=[item[@"required"] boolValue];
  constants[constant.name]=constant;
 }
 return [constants copy];
}
// MTLDynamicLibrary: iPadOS 27's Core Image keeps its kernel language's standard library as one (CoreImage.framework/CoreImage.metallib,
// every function exported) and its kernels import from it by install name; the runtime loads it (newDynamicLibraryWithURL:error:) and a
// pipeline stage searches it (preloadedLibraries), or loads it by the install name its library imports from when the pipeline is made.
@interface NBDynamicLibrary : NBObject
@property(nonatomic) NmbDynamicLibrary *handle;
@end
@implementation NBDynamicLibrary
- (void)dealloc {if(_handle)nmb_dynamic_library_release(_handle);}
- (NSString *)installName {
 const size_t n=nmb_dynamic_library_install_name(_handle,nullptr,0);std::string name(n+1,'\0');
 nmb_dynamic_library_install_name(_handle,name.data(),name.size());name.resize(n);return @(name.c_str());
}
- (BOOL)serializeToURL:(NSURL *)url error:(NSError **)error {if(error)*error=nbError(@"serializing a dynamic library is not implemented");return NO;}
@end
@protocol NBAttributeFields <NSObject>
@property(nonatomic,copy) NSString *name;
@property(nonatomic) NSUInteger attributeIndex;
@property(nonatomic) MTLDataType attributeType;
@property(nonatomic,getter=isActive) BOOL active;
@property(nonatomic,getter=isPatchData) BOOL patchData;
@property(nonatomic,getter=isPatchControlPointData) BOOL patchControlPointData;
@end
@interface NBFunctionAttribute : MTLAttribute <NBAttributeFields>
@end
@interface NBVertexAttribute : MTLVertexAttribute <NBAttributeFields>
@end
@implementation NBFunctionAttribute
@synthesize name,attributeIndex,attributeType,active,patchData,patchControlPointData;
@end
@implementation NBVertexAttribute
@synthesize name,attributeIndex,attributeType,active,patchData,patchControlPointData;
@end
static void libraryAirBytes(NBLibrary *library,const void *bytes,size_t length) {
 const uint8_t *file=(const uint8_t *)bytes;
 library.bytes=file;library.length=length;
 if(length<8 || memcmp(file,"\xca\xfe\xba\xbe",4))return;
 auto word=[&](size_t at) {return ((uint32_t)file[at]<<24)|((uint32_t)file[at+1]<<16)|((uint32_t)file[at+2]<<8)|file[at+3];};
 const uint32_t count=word(4);
 if(count>(length-8)/20)return;
 for(uint32_t i=0;i<count;i++) {
  const size_t at=8+20*(size_t)i;if(at>length || length-at<20)return;
  if(word(at)!=0x01000017)continue;
  const size_t offset=word(at+8),size=word(at+12);
  if(offset>length || size>length-offset)return;
  library.bytes=file+offset;library.length=size;return;
 }
}
// ---- function reflection (UniXNU-piano tooling/metal/turnip-a830/frontend 0010, 2026-11-22, MIT as the file) ----
// _MTLFunction's returnType and arguments for a visible (stitchable) function: Core Image's modern CIKL path reflects every kernel of a
// library it compiled from source (reflect(CIKernelLibrary): returnType's dataType, each argument's type, name and dataTypeDescription,
// a struct's typeName and members) and without the answers its kernels could not be made. The answers are the
// function's own: the signature the compiler wrote into its AIR (AirSignature.h reads it from the function's bitcode in its library's
// metallib), turned into objects as Apple's Metal answers the same compiled function (qualified field by field against Apple's Metal
// on a Mac). A function whose AIR says nothing of the kind, or holds a type outside that
// qualified set, answers nil with one line in the log, never a guessed signature.
#include "AirSignature.h"
static NSData *functionBitcode(NBFunction *function);
// A selector these lack is answered nil/0 and noted once, as NBObject's (they derive from Metal's own classes: Core Image tells a
// struct type from a plain one by its class).
#define NB_REFLECTION_ANSWERS_MISSING \
 - (NSMethodSignature *)methodSignatureForSelector:(SEL)selector { \
  NSMethodSignature *signature=[super methodSignatureForSelector:selector];return signature?signature:missingSignature(self,selector); \
 } \
 - (void)forwardInvocation:(NSInvocation *)invocation {answerMissing(invocation);}
@interface NBFunctionType : MTLType
@property(nonatomic) MTLDataType nbDataType;
@end
@implementation NBFunctionType
NB_REFLECTION_ANSWERS_MISSING
- (MTLDataType)dataType {return _nbDataType;}
- (NSString *)description {return [NSString stringWithFormat:@"<NBFunctionType %lu>",(unsigned long)_nbDataType];}
@end
@interface NBFunctionStructType : MTLStructType
@property(nonatomic,copy) NSString *nbTypeName;
@property(nonatomic,copy) NSArray *nbMembers;
@end
@implementation NBFunctionStructType
NB_REFLECTION_ANSWERS_MISSING
- (MTLDataType)dataType {return MTLDataTypeStruct;}
- (NSString *)typeName {return _nbTypeName;}
- (NSArray<MTLStructMember *> *)members {return _nbMembers;}
- (BOOL)isIndirectArgumentBuffer {return NO;}
- (MTLStructMember *)memberByName:(NSString *)name {
 for(MTLStructMember *member in _nbMembers)if([member.name isEqualToString:name])return member;
 return nil;
}
- (NSString *)description {return [NSString stringWithFormat:@"<NBFunctionStructType %@ %lu members>",_nbTypeName,(unsigned long)_nbMembers.count];}
@end
@interface NBFunctionTextureType : MTLTextureReferenceType
@property(nonatomic) MTLDataType nbTexelType;
@property(nonatomic) MTLTextureType nbTextureType;
@property(nonatomic) MTLBindingAccess nbAccess;
@property(nonatomic) BOOL nbDepth;
@end
@implementation NBFunctionTextureType
NB_REFLECTION_ANSWERS_MISSING
- (MTLDataType)dataType {return MTLDataTypeTexture;}
- (MTLDataType)textureDataType {return _nbTexelType;}
- (MTLTextureType)textureType {return _nbTextureType;}
- (MTLBindingAccess)access {return _nbAccess;}
- (BOOL)isDepthTexture {return _nbDepth;}
@end
@interface NBFunctionPointerType : MTLPointerType
@property(nonatomic) MTLDataType nbElementType;
@property(nonatomic) NSUInteger nbAlignment,nbDataSize;
@property(nonatomic,strong) NBFunctionType *nbElementDescription;
@end
@implementation NBFunctionPointerType
NB_REFLECTION_ANSWERS_MISSING
- (MTLDataType)dataType {return MTLDataTypePointer;}
- (MTLDataType)elementType {return _nbElementType;}
- (MTLBindingAccess)access {return MTLBindingAccessReadOnly;}
- (NSUInteger)alignment {return _nbAlignment;}
- (NSUInteger)dataSize {return _nbDataSize;}
- (BOOL)elementIsArgumentBuffer {return NO;}
- (BOOL)elementIsIndirectArgumentBuffer {return NO;}
- (BOOL)isConstantBuffer {return NO;}
- (id)elementTypeDescription {return _nbElementDescription;}
- (MTLStructType *)elementStructType {return nil;}
- (MTLArrayType *)elementArrayType {return nil;}
- (id)structType {return nil;}
@end
@interface NBFunctionArrayType : MTLArrayType
@property(nonatomic) MTLDataType nbElementType;
@property(nonatomic) NSUInteger nbLength,nbStride;
@property(nonatomic,strong) NBFunctionType *nbElementDescription;
@end
@implementation NBFunctionArrayType
NB_REFLECTION_ANSWERS_MISSING
- (MTLDataType)dataType {return MTLDataTypeArray;}
- (MTLDataType)elementType {return _nbElementType;}
- (NSUInteger)arrayLength {return _nbLength;}
- (NSUInteger)stride {return _nbStride;}
- (id)elementTypeDescription {return _nbElementDescription;}
- (NSUInteger)aluType {return 0;}
- (NSUInteger)argumentIndexStride {return 0;}
- (NSUInteger)indirectArgumentIndexStride {return 0;}
- (BOOL)isIndirectArgumentBuffer {return NO;}
- (NSUInteger)pixelFormat {return 0;}
- (MTLStructType *)elementStructType {return nil;}
- (MTLArrayType *)elementArrayType {return nil;}
- (MTLPointerType *)elementPointerType {return nil;}
- (MTLTextureReferenceType *)elementTextureReferenceType {return nil;}
- (id)elementTensorReferenceType {return nil;}
@end
@interface NBFunctionStructMember : MTLStructMember
@property(nonatomic,copy) NSString *nbName;
@property(nonatomic) NSUInteger nbOffset;
@property(nonatomic) MTLDataType nbDataType;
@property(nonatomic,strong) id nbDescription;   // a struct, array, pointer or texture member's type (nil for a value or a sampler)
@end
@implementation NBFunctionStructMember
NB_REFLECTION_ANSWERS_MISSING
- (NSString *)name {return _nbName;}
- (NSUInteger)offset {return _nbOffset;}
- (MTLDataType)dataType {return _nbDataType;}
- (id)dataTypeDescription {return _nbDescription;}
- (MTLStructType *)structType {return [_nbDescription isKindOfClass:[NBFunctionStructType class]]?_nbDescription:nil;}
- (MTLArrayType *)arrayType {return [_nbDescription isKindOfClass:[NBFunctionArrayType class]]?_nbDescription:nil;}
- (MTLPointerType *)pointerType {return [_nbDescription isKindOfClass:[NBFunctionPointerType class]]?_nbDescription:nil;}
- (MTLTextureReferenceType *)textureReferenceType {return [_nbDescription isKindOfClass:[NBFunctionTextureType class]]?_nbDescription:nil;}
- (id)tensorReferenceType {return nil;}
- (id)indirectArgumentType {return nil;}
- (NSUInteger)argumentIndex {return 0;}
- (NSUInteger)indirectArgumentIndex {return 0;}
- (NSUInteger)aluType {return 0;}
- (NSUInteger)pixelFormat {return 0;}
- (NSUInteger)raster_order_group {return 0;}
- (NSUInteger)render_target {return 0xffffffffu;}
- (NSUInteger)renderTargetIndex {return 0xffffffffu;}
@end
// One argument as MTLBindingInternal answers it for a visible function: its name, its kind (`type`) and its type (dataTypeDescription);
// everything a pipeline binding has (index, usage, buffer and threadgroup layouts) is zero, as there.
@interface NBFunctionArgument : MTLArgument
@property(nonatomic,copy) NSString *nbName;
@property(nonatomic) NSInteger nbType;
@property(nonatomic,strong) id nbDescription;
@property(nonatomic) MTLDataType nbTextureDataType;
@property(nonatomic) MTLTextureType nbTextureType;
@property(nonatomic) BOOL nbDepth;
@end
@implementation NBFunctionArgument
NB_REFLECTION_ANSWERS_MISSING
- (NSString *)name {return _nbName;}
- (MTLArgumentType)type {return (MTLArgumentType)_nbType;}
- (id)dataTypeDescription {return _nbDescription;}
- (MTLBindingAccess)access {return MTLBindingAccessReadOnly;}
- (BOOL)aliasImplicitImageBlock {return NO;}
- (NSUInteger)aliasImplicitImageBlockRenderTarget {return 0;}
- (NSUInteger)arrayLength {return 0;}
- (MTLPointerType *)bufferPointerType {return nil;}
- (NSUInteger)builtInDataType {return 0;}
- (NSUInteger)builtInType {return 0;}
- (NSUInteger)imageBlockDataSize {return 0;}
- (NSUInteger)imageBlockKind {return 0;}
- (id)imageBlockMasterStructMembers {return nil;}
- (NSUInteger)index {return 0;}
- (BOOL)isActive {return NO;}
- (BOOL)isArgument {return NO;}
- (BOOL)isUsed {return NO;}
- (BOOL)isVertexDescriptorBuffer {return NO;}
- (id)structType {return nil;}
- (MTLDataType)textureDataType {return _nbTextureDataType;}
- (MTLTextureType)textureType {return _nbTextureType;}
- (BOOL)isDepthTexture {return _nbDepth;}
- (MTLDataType)threadgroupMemoryDataType {return MTLDataTypeNone;}
- (MTLStructType *)threadgroupMemoryStructType {return nil;}
- (NSString *)description {return [NSString stringWithFormat:@"<NBFunctionArgument %@ kind %ld>",_nbName,(long)_nbType];}
@end
// Apple's Metal for the qualified set (Metal 4.0 visible functions on macOS 27.2.1, QUAL.md): a value argument is binding kind 18 with
// its MTLType, a struct 29, a texture 2 (its texel type and texture type on the binding too), a sampler 3 with no type, a pointer or
// reference 28 with an MTLPointerType; a void result is data type 61. Members: a value or a sampler has no type object; a struct
// member's struct has an empty typeName (the argument's struct names its own); a pointer member's element type object is data type 0
// (an argument's is the element's).
static MTLDataType reflectedScalar(const std::string &s) {
 static const std::pair<const char *,MTLDataType> table[]={{"float",MTLDataTypeFloat},{"half",MTLDataTypeHalf},{"int",MTLDataTypeInt},
  {"uint",MTLDataTypeUInt},{"short",MTLDataTypeShort},{"ushort",MTLDataTypeUShort},{"char",MTLDataTypeChar},{"uchar",MTLDataTypeUChar},
  {"bool",MTLDataTypeBool},{"long",MTLDataTypeLong},{"ulong",MTLDataTypeULong}};
 for(auto &entry:table)if(s==entry.first)return entry.second;
 return MTLDataTypeNone;
}
// The data type of a scalar, vector or matrix (MTLDataTypeNone for anything else): a vector is its scalar's type plus lanes - 1, a
// float or half matrix of C columns and R rows the 2x2 type plus 3 (C - 2) + (R - 2).
static MTLDataType reflectedValueType(const air_signature::Type &t) {
 using K=air_signature::Type;
 if(t.kind==K::Scalar)return reflectedScalar(t.scalar);
 if(t.kind==K::Vector && t.element) {
  const MTLDataType base=reflectedScalar(t.element->scalar);
  return base==MTLDataTypeNone?MTLDataTypeNone:(MTLDataType)(base+t.count-1);
 }
 if(t.kind==K::Matrix && t.element) {
  const MTLDataType base=t.element->scalar=="float"?MTLDataTypeFloat2x2:t.element->scalar=="half"?MTLDataTypeHalf2x2:MTLDataTypeNone;
  return base==MTLDataTypeNone?MTLDataTypeNone:(MTLDataType)(base+3*(t.columns-2)+(t.rows-2));
 }
 return MTLDataTypeNone;
}
static NBFunctionType *reflectedPlainType(MTLDataType type) {NBFunctionType *t=[NBFunctionType new];t.nbDataType=type;return t;}
static NBFunctionTextureType *reflectedTexture(const air_signature::Type &t,std::string &why) {
 static const std::pair<const char *,MTLTextureType> kinds[]={{"texture_1d",MTLTextureType1D},{"texture_2d",MTLTextureType2D},
  {"texture_2d_array",MTLTextureType2DArray},{"texture_2d_ms",MTLTextureType2DMultisample},{"texture_cube",MTLTextureTypeCube},
  {"texture_3d",MTLTextureType3D},{"depth_2d",MTLTextureType2D}};
 static const std::pair<const char *,MTLBindingAccess> accesses[]={{"sample",MTLBindingAccessReadOnly},{"read",MTLBindingAccessReadOnly},
  {"write",MTLBindingAccessWriteOnly},{"read_write",MTLBindingAccessReadWrite}};
 NBFunctionTextureType *texture=[NBFunctionTextureType new];
 bool kind=false,access=false;
 for(auto &k:kinds)if(t.texture==k.first){texture.nbTextureType=k.second;kind=true;}
 for(auto &a:accesses)if(t.access==a.first){texture.nbAccess=a.second;access=true;}
 const MTLDataType texel=t.element?reflectedScalar(t.element->scalar):MTLDataTypeNone;
 if(!kind || !access || texel==MTLDataTypeNone){why="a texture outside the qualified set: "+t.texture+"/"+t.access;return nil;}
 texture.nbTexelType=texel;texture.nbDepth=!t.texture.compare(0,6,"depth_");
 return texture;
}
static NBFunctionPointerType *reflectedPointer(const air_signature::Type &t,bool member,std::string &why) {
 const MTLDataType element=t.element?reflectedValueType(*t.element):MTLDataTypeNone;
 if(element==MTLDataTypeNone || t.element->addressSpace<0 || t.element->addressSpace>2) {
  why="a pointer or reference outside the qualified set (a value in the thread, device or constant space)";return nil;
 }
 NBFunctionPointerType *pointer=[NBFunctionPointerType new];
 pointer.nbElementType=element;pointer.nbAlignment=(NSUInteger)t.element->align;pointer.nbDataSize=(NSUInteger)t.element->size;
 pointer.nbElementDescription=reflectedPlainType(member?MTLDataTypeNone:element);
 return pointer;
}
static NBFunctionStructType *reflectedStruct(const air_signature::Type &t,bool member,std::string &why,int depth=0);
static NBFunctionStructMember *reflectedMember(const air_signature::Field &f,std::string &why,int depth) {
 using K=air_signature::Type;
 const air_signature::Type &t=*f.type;
 NBFunctionStructMember *m=[NBFunctionStructMember new];m.nbName=@(f.name.c_str());m.nbOffset=(NSUInteger)f.offset;
 if(!m.nbName){why="a member name that is not UTF-8";return nil;}
 switch(t.kind) {
  case K::Scalar:case K::Vector:case K::Matrix:
   m.nbDataType=reflectedValueType(t);
   if(m.nbDataType==MTLDataTypeNone){why="a member value type outside the qualified set";return nil;}
   return m;
  case K::Sampler:m.nbDataType=MTLDataTypeSampler;return m;
  case K::Texture:m.nbDataType=MTLDataTypeTexture;m.nbDescription=reflectedTexture(t,why);return m.nbDescription?m:nil;
  case K::Pointer:case K::Reference:m.nbDataType=MTLDataTypePointer;m.nbDescription=reflectedPointer(t,true,why);return m.nbDescription?m:nil;
  case K::Struct:m.nbDataType=MTLDataTypeStruct;m.nbDescription=reflectedStruct(t,true,why,depth+1);return m.nbDescription?m:nil;
  case K::Array: {
   if(!t.element || t.element->kind!=K::Scalar || !t.count){why="an array member outside the qualified set (of scalars)";return nil;}
   NBFunctionArrayType *array=[NBFunctionArrayType new];
   array.nbElementType=reflectedScalar(t.element->scalar);array.nbLength=(NSUInteger)t.count;array.nbStride=(NSUInteger)(t.size/t.count);
   array.nbElementDescription=reflectedPlainType(array.nbElementType);
   if(array.nbElementType==MTLDataTypeNone){why="an array of an unknown scalar";return nil;}
   m.nbDataType=MTLDataTypeArray;m.nbDescription=array;return m;
  }
  default:why="a member of an unqualified kind";return nil;
 }
}
static NBFunctionStructType *reflectedStruct(const air_signature::Type &t,bool member,std::string &why,int depth) {
 if(depth>8){why="structs nested too deep";return nil;}
 NBFunctionStructType *type=[NBFunctionStructType new];
 type.nbTypeName=member?@"":@(t.name.c_str());
 if(!type.nbTypeName){why="a struct name that is not UTF-8";return nil;}
 NSMutableArray *members=[NSMutableArray array];
 for(const air_signature::Field &f:t.fields) {
  NBFunctionStructMember *m=reflectedMember(f,why,depth);
  if(!m)return nil;
  [members addObject:m];
 }
 type.nbMembers=members;
 return type;
}
static id reflectedResult(const air_signature::Type &t,std::string &why) {
 using K=air_signature::Type;
 if(t.kind==K::Void)return reflectedPlainType((MTLDataType)61);
 if(t.kind==K::Struct)return reflectedStruct(t,false,why);
 const MTLDataType type=reflectedValueType(t);
 if(type==MTLDataTypeNone){why="a result type outside the qualified set";return nil;}
 return reflectedPlainType(type);
}
static NBFunctionArgument *reflectedArgument(const air_signature::Argument &a,std::string &why) {
 using K=air_signature::Type;
 const air_signature::Type &t=*a.type;
 NBFunctionArgument *argument=[NBFunctionArgument new];argument.nbName=@(a.name.c_str());
 if(!argument.nbName){why="an argument name that is not UTF-8";return nil;}
 switch(t.kind) {
  case K::Scalar:case K::Vector:case K::Matrix: {
   const MTLDataType type=reflectedValueType(t);
   if(type==MTLDataTypeNone){why="an argument value type outside the qualified set";return nil;}
   argument.nbType=18;argument.nbDescription=reflectedPlainType(type);return argument;
  }
  case K::Struct:argument.nbType=29;argument.nbDescription=reflectedStruct(t,false,why);return argument.nbDescription?argument:nil;
  case K::Sampler:argument.nbType=MTLBindingTypeSampler;return argument;
  case K::Texture: {
   if(t.access!="sample" && t.access!="read"){why="a texture argument written by the function (not qualified)";return nil;}
   NBFunctionTextureType *texture=reflectedTexture(t,why);
   if(!texture)return nil;
   argument.nbType=MTLBindingTypeTexture;argument.nbDescription=texture;
   argument.nbTextureDataType=texture.nbTexelType;argument.nbTextureType=texture.nbTextureType;argument.nbDepth=texture.nbDepth;
   return argument;
  }
  case K::Pointer:case K::Reference:
   argument.nbType=28;argument.nbDescription=reflectedPointer(t,false,why);return argument.nbDescription?argument:nil;
  default:why="an argument of an unqualified kind";return nil;
 }
}
// The signature of `function` (its own bitcode in its library's metallib) as Metal's objects, or false with the reason.
static bool reflectFunction(NBFunction *function,id *result,NSArray **arguments,std::string &why) {
 NSData *bitcode=function.library?functionBitcode(function):nil;
 if(!bitcode){why=function.library?"its library has no bitcode under its name":"no library of its own (made without one)";return false;}
 air_signature::Signature signature;
 if(!air_signature::read((const uint8_t *)bitcode.bytes,bitcode.length,(function.sourceName?:function.name).UTF8String?:"",signature,
                         why))return false;
 id made=reflectedResult(*signature.result,why);
 if(!made)return false;
 NSMutableArray *list=[NSMutableArray array];
 for(const air_signature::Argument &a:signature.arguments) {
  NBFunctionArgument *argument=reflectedArgument(a,why);
  if(!argument)return false;
  [list addObject:argument];
 }
 *result=made;*arguments=list;
 return true;
}
@implementation NBFunction
// _MTLFunction's returnType and arguments (function reflection above): read once from the function's AIR; nil with one log line
// when it states no visible signature or one outside the qualified set.
- (void)nb_reflect {
 @synchronized(self) {
  if(_nbReflected)return;
  _nbReflected=YES;
  id result=nil;NSArray *arguments=nil;std::string why;
  if(reflectFunction(self,&result,&arguments,why)){_nbReturnType=result;_nbArguments=arguments;return;}
  static std::atomic<int> told{0};
  if(told.fetch_add(1)<64)NBLOG(@"native-metal: function reflection: %@: %s (returnType and arguments answered nil)",_name?:@"?",why.c_str());
 }
}
- (id)returnType {[self nb_reflect];return _nbReturnType;}
- (NSArray *)arguments {[self nb_reflect];return _nbArguments;}
- (NSString *)formattedDescription:(NSUInteger)indent {
 NSString *padding=[@"" stringByPaddingToLength:MIN(indent,(NSUInteger)128) withString:@" " startingAtIndex:0];
 return [NSString stringWithFormat:@"%@<NBFunction: %@>",padding,_name ?: @"unnamed"];
}
- (NSString *)description {return [self formattedDescription:0];}
- (NSArray *)attributesOfClass:(Class)cls {
 if(!_handle)return nil;
 int32_t count=nmb_function_attribute_count(_handle);if(count<=0)return nil;
 NSMutableArray *attributes=[NSMutableArray arrayWithCapacity:count];
 for(int32_t i=0;i<count;i++) {
  char name[1024];uint64_t facts[5]={};
  size_t length=nmb_function_attribute_at(_handle,(uint32_t)i,name,sizeof name,facts);
  if(!length || length>sizeof name)return nil;
  id<NBAttributeFields> a=[cls new];a.name=@(name);a.attributeIndex=facts[0];a.attributeType=(MTLDataType)facts[1];
  a.active=facts[2];a.patchData=facts[3];a.patchControlPointData=facts[4];[attributes addObject:a];
 }
 return attributes;
}
- (NSArray *)stageInputAttributes {return [self attributesOfClass:NBFunctionAttribute.class];}
- (NSArray *)vertexAttributes {return self.functionType==MTLFunctionTypeVertex?[self attributesOfClass:NBVertexAttribute.class]:nil;}
- (void)dealloc {DetailSpan timing(8,(uintptr_t)_handle);if(_handle)nmb_function_release(_handle);}
- (NSDictionary<NSString *,MTLFunctionConstant *> *)functionConstantsDictionary {
 @synchronized(self) {
  if(!_constantsDictionary) {
   if(!_handle)return @{};
   // Unspecialized functions of one library share immutable metadata. VFX makes fresh
   // function objects while preparing cached shaders; do not rebuild their JSON each frame.
   if(_constantValues) {
    _constantsDictionary=@{};
   } else if(_library) {
    @synchronized(_library) {
     _constantsDictionary=_library.functionConstants[_sourceName];
     if(!_constantsDictionary) {
      _constantsDictionary=functionConstantsDictionary(_handle);
      if(_constantsDictionary) {
       if(!_library.functionConstants)_library.functionConstants=[NSMutableDictionary new];
       _library.functionConstants[_sourceName]=_constantsDictionary;
      }
     }
    }
   } else {
    _constantsDictionary=functionConstantsDictionary(_handle);
   }
  }
  return _constantsDictionary;
 }
}
// _MTLFunction's bitCodeHash (32 bytes), read by the stitched-library path (createStitchingScriptHash): a digest naming this function
// object, its name and a serial no other function in the process has.
- (const void *)bitCodeHash {
 @synchronized(self) {
  if(!_bitCodeHashData) {
   static std::atomic<uint64_t> serial;
   NSData *text=[[NSString stringWithFormat:@"%@#%llu",_name,(unsigned long long)++serial] dataUsingEncoding:NSUTF8StringEncoding];
   NSMutableData *digest=[NSMutableData dataWithLength:CC_SHA256_DIGEST_LENGTH];
   CC_SHA256(text.bytes,(CC_LONG)text.length,(unsigned char *)digest.mutableBytes);
   _bitCodeHashData=digest;
  }
  return _bitCodeHashData.bytes;
 }
}
- (MTLFunctionOptions)options {return MTLFunctionOptionNone;}
- (id<MTLArgumentEncoder>)newArgumentEncoderWithBufferIndex:(NSUInteger)index {
 return _handle?argumentEncoder(nmb_function_argument_encoder(_handle,(uint32_t)index),"newArgumentEncoderWithBufferIndex"):nil;
}
- (id<MTLArgumentEncoder>)newArgumentEncoderWithBufferIndex:(NSUInteger)index reflection:(MTLAutoreleasedArgument *)reflection {
 if(reflection)*reflection=nil;
 return [self newArgumentEncoderWithBufferIndex:index];
}
- (MTLPatchType)patchType {return _handle?(MTLPatchType)nmb_function_patch_type(_handle):MTLPatchTypeNone;}
- (NSInteger)patchControlPointCount {return _handle?(NSInteger)nmb_function_patch_control_point_count(_handle):0;}
@end
// The target's own accessors of MTLFunctionConstantValues (as the offline frontend reads them); their ABI is checked before any call.
@interface MTLFunctionConstantValues (NBOriginalConstantAccess)
- (NSArray *)newIndexedConstantArray;
- (NSArray *)newNamedConstantArray;
@end
@protocol NBOriginalConstantValue
- (NSUInteger)dataType;
- (void *)data;
- (NSUInteger)index;
- (NSString *)name;
@end
static bool methodABI(id object,SEL selector,const char *encoding) {
 Method method=class_getInstanceMethod(object_getClass(object),selector);
 return method && !strcmp(method_getTypeEncoding(method),encoding);
}
// Packed bytes of scalar and vector function constants.
static uint64_t constantBytes(uint64_t type) {
 switch(type) {
  case 3:case 29:case 33:return 4;
  case 4:case 30:case 34:return 8;
  case 5:case 31:case 35:return 12;
  case 6:case 32:case 36:return 16;
  case 16:case 37:case 41:case 121:return 2;
  case 17:case 38:case 42:case 122:return 4;
  case 18:case 39:case 43:case 123:return 6;
  case 19:case 40:case 44:case 124:return 8;
  case 45:case 49:case 53:return 1;
  case 46:case 50:case 54:return 2;
  case 47:case 51:case 55:return 3;
  case 48:case 52:case 56:return 4;
  case 81:case 85:return 8;
  case 82:case 86:return 16;
  case 83:case 87:return 24;
  case 84:case 88:return 32;
  default:return 0;
 }
}
static std::string quartzCoreCallers();
// A Core Image kernel library (metallib file_type 1: ci_stdlib, ci_filters, ci_raw, ci_stdlib_h) lists its kernels as TYPE 5 entries over
// one shared module. Metal names none of them (functionNames is empty) yet answers newFunctionWithName: and
// newFunctionWithName:constantValues:error: with a function of functionType 4 (Apple's Metal on macOS 26.5.1 with its own ci_stdlib.metallib:
// _add, _srcOver). Core Image's DAG path takes its precompiled kernels so (CI::MetalDAGHelper::get_precompiled_kernel) and stitches them;
// without them create_metal_dag ended in a null program and iconservicesagent crashed in create_program_and_arguments. Such a function has
// no runtime handle: it is stitched from its bitcode (functionBitcode) and refused as a pipeline's own function.
static NBFunction *ciKernelFunction(NBLibrary *library,NSString *name);
static bool forEachLibraryEntry(NBLibrary *library,const std::function<bool(const std::string &,int)> &visit);
static NSError *functionLookupError(NBLibrary *library, NSString *name, NSString *detail) {
 const char *wanted = name.UTF8String;
 bool found = false;
 // Core Image can search several libraries for the same kernel. Keep a missing
 // function distinguishable from a failure to specialize a function that exists.
 if(wanted && forEachLibraryEntry(library,[&](const std::string &entry,int) {
  found = entry == wanted;
  return !found;
 }) && !found) {
  return [NSError errorWithDomain:MTLLibraryErrorDomain code:MTLLibraryErrorFunctionNotFound
                         userInfo:@{NSLocalizedDescriptionKey:detail}];
 }
 return nbError(detail);
}
// Shared ABI-checked unpacker for MTLFunctionConstantValues (used by specialization and stitching).
static bool unpackConstantValues(MTLFunctionConstantValues *values,NSArray **indexedOut,NSArray **namedOut,
                                 const std::function<void(bool,NSUInteger,NSString *,NSUInteger,const void *,uint64_t)> &visit,
                                 NSString **errorOut) {
 if(!values || !methodABI(values,@selector(newIndexedConstantArray),"@16@0:8") || !methodABI(values,@selector(newNamedConstantArray),"@16@0:8")) {
  if(errorOut)*errorOut=@"unqualified function constant values";return false;
 }
 NSArray *indexed=[values newIndexedConstantArray],*named=[values newNamedConstantArray];
 if(indexedOut)*indexedOut=indexed;if(namedOut)*namedOut=named;
 for(unsigned group=0;group<2;group++)for(id value in (group?named:indexed)) {
  if(!methodABI(value,@selector(dataType),"Q16@0:8") || !methodABI(value,@selector(data),"^v16@0:8") ||
     !methodABI(value,group?@selector(name):@selector(index),group?"@16@0:8":"Q16@0:8")) {
   if(errorOut)*errorOut=@"unqualified constant value ABI";return false;
  }
  id<NBOriginalConstantValue> v=value;
  const uint64_t bytes=constantBytes(v.dataType);
  if(!bytes || !v.data){if(errorOut)*errorOut=[NSString stringWithFormat:@"constant type %lu is not qualified",(unsigned long)v.dataType];return false;}
  visit(group!=0,group?0:v.index,group?v.name:nil,v.dataType,v.data,bytes);
 }
 return true;
}
@implementation NBLibrary
- (void)dealloc {DetailSpan timing(9,(uintptr_t)_handle);nmb_library_release(_handle);}
- (id<MTLFunction>)newFunctionWithName:(NSString *)name constantValues:(MTLFunctionConstantValues *)values error:(NSError **)error {
 return [self nb_newFunctionWithName:name constantValues:values zeroRest:NO error:error];
}
// zeroRest: every constant the function declares that values leaves out is zero (nmb_function_new_specialized_zero_rest); only for the
// retry of a pipeline the runtime refused because such a constant had no value.
- (id<MTLFunction>)nb_newFunctionWithName:(NSString *)name constantValues:(MTLFunctionConstantValues *)values zeroRest:(BOOL)zeroRest
                                    error:(NSError **)error {
 if(NBFunction *kernel=ciKernelFunction(self,name)){if(error)*error=nil;return (id<MTLFunction>)kernel;}
 if(!values)values=[MTLFunctionConstantValues new];
 if(!name){if(error)*error=nbError(@"unqualified function constant values");return nil;}
 MTLFunctionConstantValues *snapshot=[values copy];
 NSArray *indexed __attribute__((objc_precise_lifetime))=nil,*named __attribute__((objc_precise_lifetime))=nil;
 std::vector<NmbConstant> constants;
 NSString *unpackErr=nil;
 if(!unpackConstantValues(snapshot,&indexed,&named,[&](bool isNamed,NSUInteger idx,NSString *cname,NSUInteger dt,const void *data,uint64_t bytes) {
  constants.push_back({dt,isNamed?0:idx,isNamed?cname.UTF8String:nullptr,data,bytes});
 },&unpackErr)) {if(error)*error=nbError(unpackErr);return nil;}
 // QuartzCore's generic vertex functions take the actual texcoord counts from buffer 0.
 // Without both optional FCs, the AIR static initializer loses its generic texture/chroma
 // matrix predicates. Give the bridge defined operands without changing the runtime counts.
 if([name isEqualToString:@"fixed_vert_lph_gen"] || [name isEqualToString:@"fixed_vert_lpf_gen"]) {
  static const char *const countNames[]={"fc_texcoord_count0","fc_texcoord_count1"};
  bool generic=false, hasCount[2]={};
  for(const NmbConstant &c:constants) {
   if(c.type==MTLDataTypeBool && (c.name?strcmp(c.name,"fc_generic")==0:c.index==0))
    generic=*(const uint8_t *)c.bytes==1;
   for(unsigned i=0;i<2;i++)
    if(c.name?strcmp(c.name,countNames[i])==0:c.index==53+i)hasCount[i]=true;
  }
  if(generic && (!hasCount[0] || !hasCount[1])) {
   static const uint8_t zero=0;
   for(unsigned i=0;i<2;i++)
    if(!hasCount[i])constants.push_back({MTLDataTypeUChar,0,countNames[i],&zero,sizeof zero});
   static std::atomic_flag noted=ATOMIC_FLAG_INIT;
   if(!noted.test_and_set(std::memory_order_relaxed))
    NBLOG(@"native-metal: QuartzCore generic vertex texcoord matrices enabled (%@)",name);
  }
 }
 std::string text;
 for(const NmbConstant &c:constants) {
  char head[32];if(!c.name)snprintf(head,sizeof head,"#%llu",(unsigned long long)c.index);
  text+=text.empty()?"":" ";text+=c.name?c.name:head;snprintf(head,sizeof head,":%llu:",(unsigned long long)c.type);text+=head;
  for(uint64_t i=0;i<c.length;i++){snprintf(head,sizeof head,"%02x",((const uint8_t *)c.bytes)[i]);text+=head;}
 }
 const uint64_t functionBegan=nowUs();
 NmbFunction *handle=(zeroRest?nmb_function_new_specialized_zero_rest:nmb_function_new_specialized)(_handle,name.UTF8String,constants.data(),
     (uint32_t)constants.size());gTimeFunction.add(functionBegan);
 // One S line per specialization (int-155: every QuartzCore pipeline was made on its draw, and a refused generic function would leave its
 // generic pipeline unmade without a word): the function, its constants, the time, the refusal and QuartzCore's callers.
 if(!gJournalPath.empty()) {
  char head[96];snprintf(head,sizeof head,"S t=%llu us=%llu ok=%d name=",(unsigned long long)((functionBegan-gJournalBegan)/1000),
      (unsigned long long)(nowUs()-functionBegan),handle?1:0);
  journal(head+std::string(name.UTF8String?:"?")+" k="+text+(handle?std::string():" err="+std::string(lastError().UTF8String?:"?"))+" | "+quartzCoreCallers());
 }
 if(!handle){
  noteProblem([NSString stringWithFormat:@"specialized function %@: %@",name,lastError()]);
  if(error)*error=functionLookupError(self,name,[NSString stringWithFormat:@"specialized function: %@",lastError()]);
  return nil;
 }
 NBFunction *function=[NBFunction new];function.handle=handle;function.name=name;function.sourceName=name;function.functionType=(MTLFunctionType)nmb_function_type(handle);
 function.constantsText=text;function.library=self;function.constantValues=snapshot;if(error)*error=nil;return (id<MTLFunction>)function;
}
- (void)newFunctionWithName:(NSString *)name constantValues:(MTLFunctionConstantValues *)values completionHandler:(void (^)(id<MTLFunction>,NSError *))handler {
 NSError *error=nil;id<MTLFunction> function=[self newFunctionWithName:name constantValues:values error:&error];
 handler(function,error);
}
- (MTLLibraryType)type {return MTLLibraryTypeExecutable;}
// A specialized name is the exported link symbol; sourceName keeps library lookup exact.
- (id<MTLFunction>)newFunctionWithDescriptor:(MTLFunctionDescriptor *)d error:(NSError **)error {
 if(!d.name){if(error)*error=nbError(@"a function name is required");return nil;}
 NBFunction *function=(NBFunction *)(d.constantValues?[self newFunctionWithName:d.name constantValues:d.constantValues error:error]:[self newFunctionWithName:d.name]);
 if(!function){
  if(error && !d.constantValues)*error=functionLookupError(self,d.name,[NSString stringWithFormat:@"function %@: %@",d.name,lastError()]);
  return nil;
 }
 if(d.specializedName) {
  if(function.handle && !nmb_function_set_specialized_name(function.handle,d.specializedName.UTF8String)) {
   if(error)*error=nbError(lastError());return nil;
  }
  function.name=d.specializedName;
 }
 if(error)*error=nil;return (id<MTLFunction>)function;
}
- (void)newFunctionWithDescriptor:(MTLFunctionDescriptor *)d completionHandler:(void (^)(id<MTLFunction>,NSError *))handler {
 NSError *error=nil;id<MTLFunction> function=[self newFunctionWithDescriptor:d error:&error];
 if(handler)handler(function,error);
}
- (NSArray<NSString *> *)functionNames {
 NSMutableArray *names=[NSMutableArray array];
 for(uint32_t i=0,n=nmb_library_function_count(_handle);i<n;i++) {
  char name[256];nmb_library_function_name(_handle,i,name,sizeof name);[names addObject:[NSString stringWithUTF8String:name]];
 }
 return names;
}
- (NSArray<NSString *> *)nb_primeFunctionNames {
 NSMutableArray<NSString *> *names=[NSMutableArray array];
 if(!forEachLibraryEntry(self,[&](const std::string &entry,int type) {
  if((type==0 || type==2) && !entry.empty())[names addObject:@(entry.c_str())];
  return true;
 }))return self.functionNames;
 return names;
}
// _MTLLibrary's externFunctionNames: the entries of external linkage (TYPE 5), an empty array for a library without any. iPadOS 27's Core
// Image collects the precompiled kernels' names so (DAGPrecompiledKernels: [CIKernelLibrary externFunctionNames] of ci_stdlib and
// ci_filters) and links a kernel into its DAG only when its name is there or in a stitchable library; without the answer (nil, an unknown
// selector) create_metal_dag gave a null program and iconservicesagent crashed in create_program_and_arguments. Apple's Metal on macOS
// 26.5.1 answers 228 names for its ci_stdlib and 612 for ci_filters, none for a stitchable library.
- (NSArray<NSString *> *)externFunctionNames {
 NSMutableArray<NSString *> *names=[NSMutableArray array];
 forEachLibraryEntry(self,[&](const std::string &entry,int type) {
  if(type==5 && !entry.empty())if(NSString *name=@(entry.c_str()))[names addObject:name];
  return true;
 });
 return names;
}
- (id<MTLFunction>)newFunctionWithName:(NSString *)name {
 const uint64_t functionBegan=nowUs();
 if(NBFunction *kernel=ciKernelFunction(self,name)){gTimeFunction.add(functionBegan);return (id<MTLFunction>)kernel;}
 NmbFunction *handle=name?nmb_function_new(_handle,name.UTF8String):nullptr;gTimeFunction.add(functionBegan);
 if(!handle) {
  static std::atomic<int> told{0};
  if(told.fetch_add(1)<64)NBLOG(@"native-metal: function %@ refused: %@",name,lastError());
  return nil;
 }
 NBFunction *function=[NBFunction new];function.handle=handle;function.name=name;function.sourceName=name;function.functionType=(MTLFunctionType)nmb_function_type(handle);
 function.library=self;return (id<MTLFunction>)function;
}
// Shader priming (PrimeShaders.h): the function with each of its function constants set to zero, or nil.
- (id<MTLFunction>)nb_newFunctionWithZeroConstants:(NSString *)name {
 NmbFunction *handle=name?nmb_function_new_zero_constants(_handle,name.UTF8String):nullptr;
 if(!handle)return nil;
 NBFunction *function=[NBFunction new];function.handle=handle;function.name=name;function.sourceName=name;function.functionType=(MTLFunctionType)nmb_function_type(handle);
 function.library=self;
 return (id<MTLFunction>)function;
}
@end
// A function's wrapped bitcode in its library's metallib: the function list's entry NAMEd as the function, MDSZ bytes at OFFT's bitcode
// offset into the bitcode section (header: function list at 24, bitcode section offset and size at 72 and 80; tags a fourcc, a u16
// length and the bytes, up to ENDT).
static NSData *functionBitcode(NBFunction *function) {
 NBLibrary *library=function.library;
 const char *wanted=(function.sourceName?:function.name).UTF8String;
 const uint8_t *bytes=nullptr;size_t size=0;
 return nbExtractMetallibBitcode(library.bytes,library.length,wanted,&bytes,&size)?[NSData dataWithBytes:bytes length:size]:nil;
}
// Source function constant declarations cached on its library (for request 15 named lookup and required-constant validation).
static NSDictionary<NSString *,MTLFunctionConstant *> *sourceFunctionConstants(NBFunction *function) {
 if(!function.constantValues)return [function functionConstantsDictionary];
 NBLibrary *library=function.library;
 NSString *sourceName=function.sourceName?:function.name;
 if(!library || !sourceName.length)return nil;
 @synchronized(library) {if(NSDictionary *cached=library.functionConstants[sourceName])return cached;}
 NBFunction *source=(NBFunction *)[library newFunctionWithName:sourceName];
 return source?[source functionConstantsDictionary]:nil;
}
// Materialize specialized or renamed AIR via MTLCompilerService request 15 so request 14 receives resolved constants and export names.
// Ordinary functions and Core Image handleless kernels bypass request 15 and pass their source bitcode unchanged.
static NSData *stitchedFunctionBitcode(NBFunction *function,NSString **failureOut) {
 auto fail=[&](NSString *msg) -> NSData * {if(failureOut)*failureOut=msg;return nil;};
 NSData *sourceBitcode=functionBitcode(function);
 if(!sourceBitcode)return fail([NSString stringWithFormat:@"stitched function %@ has no bitcode here",function.name?:@"?"]);
 NSString *sourceName=function.sourceName?:function.name,*exportName=function.name?:sourceName;
 const bool renamed=exportName.length && sourceName.length && ![exportName isEqualToString:sourceName];
 MTLFunctionConstantValues *values=function.constantValues;
 if(!values && !renamed)return sourceBitcode;

 NSDictionary<NSString *,MTLFunctionConstant *> *decls=sourceFunctionConstants(function);
 if(function.handle && !decls)return fail([NSString stringWithFormat:@"stitched function %@ could not reflect function constants",exportName]);
 std::vector<NBFunctionConstantDecl> declList;
 for(NSString *cname in decls) {
  MTLFunctionConstant *fc=decls[cname];
  declList.push_back({cname.UTF8String?:"",fc.index,fc.required!=NO});
 }
 std::vector<NBFunctionConstantInput> inputs;
 if(values) {
  NSString *unpackErr=nil;
  if(!unpackConstantValues(values,nullptr,nullptr,[&](bool isNamed,NSUInteger idx,NSString *cname,NSUInteger dt,const void *data,uint64_t bytes) {
   NBFunctionConstantInput in={isNamed,idx,isNamed && cname.UTF8String?cname.UTF8String:"",dt,bytes,{}};
   if(bytes<=kNBMaxFunctionConstantBytes)memcpy(in.bytes,data,(size_t)bytes);
   inputs.push_back(std::move(in));
  },&unpackErr))return fail(unpackErr);
 }
 std::vector<NBCompilerFunctionConstant> entries;
 std::string resolveErr;
 if(!nbResolveStitchedConstants(declList,values!=nil,inputs,&entries,&resolveErr))
  return fail([NSString stringWithFormat:@"stitched function %@ %s",exportName,resolveErr.c_str()]);

 std::vector<uint8_t> constantData,specRequest;
 if(!nbSerializeFunctionConstants(entries.data(),entries.size(),&constantData))
  return fail(@"failed to serialize function constants for stitching");
 if(!nbBuildSpecializedFunctionRequest(sourceName.UTF8String,(const uint8_t *)sourceBitcode.bytes,sourceBitcode.length,
                                       constantData.data(),constantData.size(),renamed?exportName.UTF8String:nullptr,&specRequest))
  return fail(@"failed to build specialized function request");
 NSString *warnings=nil,*failure=nil;
 NSData *specializedLib=codeGenRequest(15,specRequest,&warnings,&failure);
 if(!specializedLib)return fail(failure?:@"specialized function compilation failed");
 const uint8_t *outBytes=nullptr;size_t outLength=0;
 if(!nbExtractMetallibBitcode((const uint8_t *)specializedLib.bytes,specializedLib.length,exportName.UTF8String,&outBytes,&outLength))
  return fail([NSString stringWithFormat:@"specialized function %@ missing from compiler archive",exportName]);
 return [NSData dataWithBytes:outBytes length:outLength];
}
// Each entry of a metallib's function list, in file order, as its name and TYPE (-1: none); false for a list that is not well formed.
static bool forEachLibraryEntry(NBLibrary *library,const std::function<bool(const std::string &,int)> &visit) {
 const uint8_t *file=library.bytes;const size_t length=library.length;
 if(!file || length<88 || memcmp(file,"MTLB",4))return false;
 uint64_t listAt;memcpy(&listAt,file+24,8);
 if(listAt>length-4)return false;
 uint32_t count;memcpy(&count,file+listAt,4);
 size_t at=listAt+4;
 for(uint32_t i=0;i<count;i++) {
  uint32_t size;if(at>length-4)return false;memcpy(&size,file+at,4);
  if(size<8 || size>length-at)return false;
  const size_t end=at+size;
  std::string entry;int type=-1;
  for(size_t t=at+4;t+4<=end && memcmp(file+t,"ENDT",4);) {
   if(t+6>end)return false;
   uint16_t n;memcpy(&n,file+t+4,2);const uint8_t *v=file+t+6;
   if(n>end-(t+6))return false;
   if(!memcmp(file+t,"NAME",4))entry.assign((const char *)v,strnlen((const char *)v,n));
   else if(!memcmp(file+t,"TYPE",4) && n>=1)type=v[0];
   t+=6+n;
  }
  if(!visit(entry,type))return true;
  at=end;
 }
 return true;
}
static NBFunction *ciKernelFunction(NBLibrary *library,NSString *name) {
 const uint8_t *file=library.bytes;const char *wanted=name.UTF8String;
 if(!file || !wanted || library.length<88 || file[10]!=1)return nil;
 NBFunction *found=nil;
 forEachLibraryEntry(library,[&](const std::string &entry,int type) {
  if(entry!=wanted)return true;
  if(type==5) {
   found=[NBFunction new];found.name=name;found.sourceName=name;found.functionType=(MTLFunctionType)4;found.library=library;
  }
  return false;
 });
 return found;
}
@interface NBComputePipeline : NBObject
@property(nonatomic) NmbComputePipeline *handle;
@end
@implementation NBComputePipeline
- (void)dealloc {DetailSpan timing(10,(uintptr_t)_handle);nmb_compute_pipeline_release(_handle);}
- (MTLResourceID)gpuResourceID {MTLResourceID id_;id_._impl=nmb_compute_pipeline_resource_id(_handle);return id_;}
- (NSUInteger)maxTotalThreadsPerThreadgroup {return nmb_compute_pipeline_max_threads(_handle);}
- (NSUInteger)threadExecutionWidth {return nmb_compute_pipeline_execution_width(_handle);}
- (NSUInteger)staticThreadgroupMemoryLength {return nmb_compute_pipeline_static_memory_length(_handle);}
- (MTLSize)requiredThreadsPerThreadgroup {
 uint64_t axes[3]={};nmb_compute_pipeline_required_threads(_handle,axes);
 return MTLSizeMake(axes[0],axes[1],axes[2]);
}
@end
@interface NBRenderPipeline : NBObject
@property(nonatomic) NmbRenderPipeline *handle;
@property(nonatomic,copy) NSString *dumpInfo;   // NATIVE_METAL_DUMP_CB: its functions, formats and vertex layout
@property(nonatomic) uint32_t stateFormat;   // its colour 0 pixel format (the DF rows)
@end
@implementation NBRenderPipeline
- (void)dealloc {DetailSpan timing(11,(uintptr_t)_handle);nmb_render_pipeline_release(_handle);}
- (MTLResourceID)gpuResourceID {MTLResourceID id_;id_._impl=nmb_render_pipeline_resource_id(_handle);return id_;}
- (NSUInteger)imageblockSampleLength {return nmb_render_pipeline_imageblock_sample_length(_handle);}
- (NSUInteger)imageblockMemoryLengthForDimensions:(MTLSize)dimensions {
 const uint64_t axes[3]={dimensions.width,dimensions.height,dimensions.depth};
 return nmb_render_pipeline_imageblock_memory_length(_handle,axes);
}
// The threadgroup size a tile dispatch of this pipeline could use: the device's limit (no tile shaders are offered).
- (NSUInteger)maxTotalThreadsPerThreadgroup {
 uint64_t s[3]={};if(!nmb_device_max_threads_per_threadgroup(gDevice,s))return 0;
 return s[0];
}
@end
@interface NBSampler : NBObject
@property(nonatomic) NmbSampler *handle;
@property(nonatomic) NmbSamplerDescriptor descriptor;   // what made it, for a binding that replaces its LOD clamps
@end
@implementation NBSampler {
 NSMutableDictionary<NSString *,NBSampler *> *_clamped;
}
- (void)dealloc {DetailSpan timing(12,(uintptr_t)_handle);nmb_sampler_release(_handle);}
- (MTLResourceID)gpuResourceID {MTLResourceID id_;id_._impl=nmb_sampler_resource_id(_handle);return id_;}
- (NSUInteger)pixelFormat {return MTLPixelFormatInvalid;}   // SPI: a sampler built from a plain descriptor names no format
// This sampler with its LOD clamps replaced (a binding's lodMinClamp:lodMaxClamp:, which GFXBench's Car Chase uses): made once per pair
// and kept, at most 64 pairs (a caller that varies them every draw starts over rather than growing without bound).
- (NBSampler *)withLodMin:(float)lodMin max:(float)lodMax {
 if(lodMin==_descriptor.lod_min && lodMax==_descriptor.lod_max)return self;
 NSString *key=[NSString stringWithFormat:@"%a %a",lodMin,lodMax];
 @synchronized(self) {
  if(!_clamped || _clamped.count>=64)_clamped=[NSMutableDictionary dictionary];
  if(NBSampler *found=_clamped[key])return found;
  NmbSamplerDescriptor d=_descriptor;d.lod_min=lodMin;d.lod_max=lodMax;
  NmbSampler *handle=nmb_sampler_new(gDevice,&d);
  if(!handle){NBLOG(@"native-metal: sampler with LOD clamps refused: %@",lastError());return nil;}
  NBSampler *sampler=[NBSampler new];sampler.handle=handle;sampler.descriptor=d;_clamped[key]=sampler;
  return sampler;
 }
}
@end
@interface NBDepthStencil : NBObject
@property(nonatomic) NmbDepthStencil *handle;
@property(nonatomic,copy) NSString *dumpInfo;   // NATIVE_METAL_DUMP_CB: its depth test and write
@end
@implementation NBDepthStencil
- (void)dealloc {DetailSpan timing(13,(uintptr_t)_handle);nmb_depth_stencil_release(_handle);}
@end

// ---- indirect command buffers ----
// MTLIndirectCommandBuffer over the runtime's (nmb_icb_*): the CPU writes a command through indirectRenderCommandAtIndex: /
// indirectComputeCommandAtIndex: and the command's setters, which write its record at once; a shader writes one through an argument
// buffer the buffer is set in (setIndirectCommandBuffer:atIndex:), once an encoder made it resident for writing. An encoder's
// executeCommandsInBuffer: runs the records as they stand when its work is submitted. WebKit's WebGPU encodes every render bundle into
// one: without them each bundle was invalid ("MTLIndirectCommandBuffer allocation failed, likely tried to encode too many commands").
@interface NBIndirectCommandBuffer : NBObject
@property(nonatomic) NmbIndirectCommandBuffer *handle;
@property(nonatomic) MTLResourceOptions options;
@property(nonatomic,strong) id<MTLHeap> parentHeap;   // always nil: no heap makes one here
@end
static void icbRefused(const char *what) {
 static std::atomic<int> told{0};
 if(told.fetch_add(1)<64)NBLOG(@"native-metal: indirect command %s refused: %@",what,lastError());
}
// One command of an indirect command buffer, by its index (kind 0 compute, 1 render); its setters write the command's record at once.
@interface NBIndirectCommand : NBObject
@property(nonatomic,strong) NBIndirectCommandBuffer *buffer;
@property(nonatomic) uint64_t index;
@property(nonatomic) uint32_t kind;
@end
@implementation NBIndirectCommand
- (void)buffer:(id<MTLBuffer>)b offset:(NSUInteger)o stride:(uint64_t)stride index:(NSUInteger)i stage:(uint32_t)stage what:(const char *)what {
 if(b && ![(id)b isKindOfClass:[NBBuffer class]]){icbRefused(what);return;}
 if(!nmb_icb_set_buffer(_buffer.handle,_index,stage,b?[(NBBuffer *)b handle]:nullptr,o,stride,(uint32_t)i))icbRefused(what);
}
- (void)reset {if(!nmb_icb_command_reset(_buffer.handle,_index,_kind))icbRefused("reset");}
- (void)setBarrier {if(!nmb_icb_command_barrier(_buffer.handle,_index,_kind,true))icbRefused("setBarrier");}
- (void)clearBarrier {if(!nmb_icb_command_barrier(_buffer.handle,_index,_kind,false))icbRefused("clearBarrier");}
@end
@interface NBIndirectRenderCommand : NBIndirectCommand
@end
@implementation NBIndirectRenderCommand
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)p {
 if(![(id)p isKindOfClass:[NBRenderPipeline class]]){icbRefused("setRenderPipelineState (a foreign or nil state)");return;}
 if(!nmb_icb_render_set_pipeline(self.buffer.handle,self.index,[(NBRenderPipeline *)p handle]))icbRefused("setRenderPipelineState");
}
- (void)setVertexBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {[self buffer:b offset:o stride:UINT64_MAX index:i stage:1 what:"setVertexBuffer"];}
- (void)setVertexBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o attributeStride:(NSUInteger)s atIndex:(NSUInteger)i {
 [self buffer:b offset:o stride:s index:i stage:1 what:"setVertexBuffer:offset:attributeStride:atIndex:"];
}
- (void)setFragmentBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {[self buffer:b offset:o stride:UINT64_MAX index:i stage:2 what:"setFragmentBuffer"];}
- (void)drawPrimitives:(MTLPrimitiveType)t vertexStart:(NSUInteger)s vertexCount:(NSUInteger)n instanceCount:(NSUInteger)c baseInstance:(NSUInteger)b {
 if(!nmb_icb_render_draw(self.buffer.handle,self.index,t,s,n,c,b))icbRefused("drawPrimitives");
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)t indexCount:(NSUInteger)n indexType:(MTLIndexType)k indexBuffer:(id<MTLBuffer>)b indexBufferOffset:(NSUInteger)o
                instanceCount:(NSUInteger)c baseVertex:(NSInteger)v baseInstance:(NSUInteger)bi {
 if(![(id)b isKindOfClass:[NBBuffer class]]){icbRefused("drawIndexedPrimitives (a foreign or nil index buffer)");return;}
 if(!nmb_icb_render_draw_indexed(self.buffer.handle,self.index,t,n,k,[(NBBuffer *)b handle],o,c,v,bi))icbRefused("drawIndexedPrimitives");
}
// A command's own render states: only a device of Apple10 draws a command with them, and this one is not; Metal's process ends where a
// command sets one (WebKit sets them on the render pass, whose state the commands inherit). Said once each kind, and dropped.
- (void)renderState:(const char *)what {
 static std::atomic<int> told{0};
 if(told.fetch_add(1)<16)NBLOG(@"native-metal: indirect command %s dropped: commands draw with the encoder's state (not Apple10)",what);
}
- (void)setDepthStencilState:(id<MTLDepthStencilState>)s {(void)s;[self renderState:"setDepthStencilState"];}
- (void)setCullMode:(MTLCullMode)m {(void)m;[self renderState:"setCullMode"];}
- (void)setFrontFacingWinding:(MTLWinding)w {(void)w;[self renderState:"setFrontFacingWinding"];}
- (void)setTriangleFillMode:(MTLTriangleFillMode)f {(void)f;[self renderState:"setTriangleFillMode"];}
- (void)setDepthClipMode:(MTLDepthClipMode)m {(void)m;[self renderState:"setDepthClipMode"];}
- (void)setDepthBias:(float)b slopeScale:(float)s clamp:(float)c {(void)b;(void)s;(void)c;[self renderState:"setDepthBias"];}
@end
@interface NBIndirectComputeCommand : NBIndirectCommand
@end
@implementation NBIndirectComputeCommand
- (void)setComputePipelineState:(id<MTLComputePipelineState>)p {
 if(![(id)p isKindOfClass:[NBComputePipeline class]]){icbRefused("setComputePipelineState (a foreign or nil state)");return;}
 if(!nmb_icb_compute_set_pipeline(self.buffer.handle,self.index,[(NBComputePipeline *)p handle]))icbRefused("setComputePipelineState");
}
- (void)setKernelBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {[self buffer:b offset:o stride:UINT64_MAX index:i stage:0 what:"setKernelBuffer"];}
- (void)setKernelBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o attributeStride:(NSUInteger)s atIndex:(NSUInteger)i {
 [self buffer:b offset:o stride:s index:i stage:0 what:"setKernelBuffer:offset:attributeStride:atIndex:"];
}
- (void)dispatch:(MTLSize)grid group:(MTLSize)group threads:(bool)threads {
 const uint64_t g[3]={grid.width,grid.height,grid.depth},t[3]={group.width,group.height,group.depth};
 if(!nmb_icb_compute_dispatch(self.buffer.handle,self.index,g,t,threads))icbRefused(threads?"concurrentDispatchThreads":"concurrentDispatchThreadgroups");
}
- (void)concurrentDispatchThreadgroups:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {[self dispatch:g group:t threads:false];}
- (void)concurrentDispatchThreads:(MTLSize)g threadsPerThreadgroup:(MTLSize)t {[self dispatch:g group:t threads:true];}
- (void)setThreadgroupMemoryLength:(NSUInteger)n atIndex:(NSUInteger)i {
 if(!nmb_icb_compute_set_threadgroup_memory(self.buffer.handle,self.index,(uint32_t)n,(uint32_t)i))icbRefused("setThreadgroupMemoryLength");
}
@end
@implementation NBIndirectCommandBuffer
- (void)dealloc {nmb_icb_release(_handle);}
- (NSUInteger)size {return (NSUInteger)nmb_icb_size(_handle);}
- (MTLResourceID)gpuResourceID {MTLResourceID id_;id_._impl=nmb_icb_resource_id(_handle);return id_;}
- (id<MTLIndirectRenderCommand>)indirectRenderCommandAtIndex:(NSUInteger)i {
 NBIndirectRenderCommand *command=[NBIndirectRenderCommand new];command.buffer=self;command.index=i;command.kind=1;
 return (id<MTLIndirectRenderCommand>)command;
}
- (id<MTLIndirectComputeCommand>)indirectComputeCommandAtIndex:(NSUInteger)i {
 NBIndirectComputeCommand *command=[NBIndirectComputeCommand new];command.buffer=self;command.index=i;command.kind=0;
 return (id<MTLIndirectComputeCommand>)command;
}
- (void)resetWithRange:(NSRange)r {if(!nmb_icb_reset(_handle,r.location,r.length))icbRefused("resetWithRange");}
- (MTLResourceOptions)resourceOptions {return _options;}
- (MTLStorageMode)storageMode {return (MTLStorageMode)((_options&MTLResourceStorageModeMask)>>MTLResourceStorageModeShift);}
- (MTLCPUCacheMode)cpuCacheMode {return (MTLCPUCacheMode)((_options&MTLResourceCPUCacheModeMask)>>MTLResourceCPUCacheModeShift);}
- (MTLHazardTrackingMode)hazardTrackingMode {return (MTLHazardTrackingMode)((_options&MTLResourceHazardTrackingModeMask)>>MTLResourceHazardTrackingModeShift);}
- (NSUInteger)allocatedSize {return (NSUInteger)nmb_icb_allocated_size(_handle);}
- (NSUInteger)heapOffset {return 0;}
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {(void)state;return MTLPurgeableStateNonVolatile;}   // its records are never purged
NB_RESOURCE_SPI
@end

// ---- argument encoders ----
// MTLArgumentEncoder over the runtime's (nmb_argument_encoder_*): each argument is the 8 bytes a program could write itself (a buffer's
// address plus the offset, any other object's gpuResourceID), written through the argument buffer's mapping at once, as Metal's encoder
// writes them. Nothing is made resident by it: the command encoders' useResource:usage: does that. WebKit's WebGPU builds every bind
// group with one; without them each of its BindGroupLayouts was invalid ("GPUDevice.createBindGroup: invalid BindGroupLayout").
static id iabBufferLayoutAt(id s,SEL,NSUInteger i);
@interface NBArgumentEncoder : NBObject
@property(nonatomic) NmbArgumentEncoder *handle;
@property(nonatomic,strong) id<MTLBuffer> argumentBuffer;   // the buffer the encoder writes, kept while it is set
@property(nonatomic,strong) id layout;                      // layout that created this encoder, if any
@end
@implementation NBArgumentEncoder
- (void)dealloc {nmb_argument_encoder_release(_handle);}
- (NSUInteger)encodedLength {return (NSUInteger)nmb_argument_encoder_encoded_length(_handle);}
- (NSUInteger)alignment {return (NSUInteger)nmb_argument_encoder_alignment(_handle);}
- (void)refused:(const char *)what {
 static std::atomic<int> told{0};
 if(told.fetch_add(1)<64)NBLOG(@"native-metal: argument encoder %s refused: %@",what,lastError());
}
- (void)foreign:(const char *)what {
 static std::atomic<int> told{0};
 if(told.fetch_add(1)<16)NBLOG(@"native-metal: argument encoder %s: an object this device did not make",what);
}
- (void)setArgumentBuffer:(id<MTLBuffer>)b startOffset:(NSUInteger)o arrayElement:(NSUInteger)e {
 if(b && ![(id)b isKindOfClass:[NBBuffer class]]){[self foreign:"setArgumentBuffer"];return;}
 if(!nmb_argument_encoder_set_argument_buffer(_handle,b?[(NBBuffer *)b handle]:nullptr,o,e)){[self refused:"setArgumentBuffer"];return;}
 _argumentBuffer=b;
}
- (void)setArgumentBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o {[self setArgumentBuffer:b startOffset:o arrayElement:0];}
- (void)setBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {
 if(b && ![(id)b isKindOfClass:[NBBuffer class]]){[self foreign:"setBuffer"];return;}
 if(!nmb_argument_encoder_set_buffer(_handle,b?[(NBBuffer *)b handle]:nullptr,o,(uint32_t)i))[self refused:"setBuffer"];
}
- (void)setBuffers:(const id<MTLBuffer> __unsafe_unretained [])b offsets:(const NSUInteger [])o withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self setBuffer:b[k] offset:o[k] atIndex:r.location+k];
}
- (void)setTexture:(id<MTLTexture>)t atIndex:(NSUInteger)i {
 if(t && ![(id)t isKindOfClass:[NBTexture class]]){[self foreign:"setTexture"];return;}
 if(!nmb_argument_encoder_set_texture(_handle,t?[(NBTexture *)t handle]:nullptr,(uint32_t)i))[self refused:"setTexture"];
}
- (void)setTextures:(const id<MTLTexture> __unsafe_unretained [])t withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self setTexture:t[k] atIndex:r.location+k];
}
- (void)setSamplerState:(id<MTLSamplerState>)s atIndex:(NSUInteger)i {
 if(s && ![(id)s isKindOfClass:[NBSampler class]]){[self foreign:"setSamplerState"];return;}
 if(!nmb_argument_encoder_set_sampler(_handle,s?[(NBSampler *)s handle]:nullptr,(uint32_t)i))[self refused:"setSamplerState"];
}
- (void)setSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])s withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self setSamplerState:s[k] atIndex:r.location+k];
}
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)p atIndex:(NSUInteger)i {
 if(p && ![(id)p isKindOfClass:[NBRenderPipeline class]]){[self foreign:"setRenderPipelineState"];return;}
 if(!nmb_argument_encoder_set_render_pipeline(_handle,p?[(NBRenderPipeline *)p handle]:nullptr,(uint32_t)i))[self refused:"setRenderPipelineState"];
}
- (void)setRenderPipelineStates:(const id<MTLRenderPipelineState> __unsafe_unretained [])p withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self setRenderPipelineState:p[k] atIndex:r.location+k];
}
- (void)setComputePipelineState:(id<MTLComputePipelineState>)p atIndex:(NSUInteger)i {
 if(p && ![(id)p isKindOfClass:[NBComputePipeline class]]){[self foreign:"setComputePipelineState"];return;}
 if(!nmb_argument_encoder_set_compute_pipeline(_handle,p?[(NBComputePipeline *)p handle]:nullptr,(uint32_t)i))[self refused:"setComputePipelineState"];
}
- (void)setComputePipelineStates:(const id<MTLComputePipelineState> __unsafe_unretained [])p withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self setComputePipelineState:p[k] atIndex:r.location+k];
}
- (void)setIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)b atIndex:(NSUInteger)i {
 if(b && ![(id)b isKindOfClass:[NBIndirectCommandBuffer class]]){[self foreign:"setIndirectCommandBuffer"];return;}
 if(!nmb_argument_encoder_set_icb(_handle,b?[(NBIndirectCommandBuffer *)b handle]:nullptr,(uint32_t)i))[self refused:"setIndirectCommandBuffer"];
}
- (void)setIndirectCommandBuffers:(const id<MTLIndirectCommandBuffer> __unsafe_unretained [])b withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self setIndirectCommandBuffer:b[k] atIndex:r.location+k];
}
- (void *)constantDataAtIndex:(NSUInteger)i {
 void *at=nmb_argument_encoder_constant_data(_handle,(uint32_t)i);
 if(!at)[self refused:"constantDataAtIndex"];
 return at;
}
- (id<MTLArgumentEncoder>)newArgumentEncoderForBufferAtIndex:(NSUInteger)i {
 NmbArgumentEncoder *nested=nmb_argument_encoder_nested(_handle,(uint32_t)i);
 if(!nested){[self refused:"newArgumentEncoderForBufferAtIndex"];return nil;}
 NBArgumentEncoder *encoder=[NBArgumentEncoder new];encoder.handle=nested;
 if(_layout)encoder.layout=iabBufferLayoutAt(_layout,nullptr,i);
 return (id<MTLArgumentEncoder>)encoder;
}
@end
static id<MTLArgumentEncoder> argumentEncoder(NmbArgumentEncoder *handle,const char *what) {
 if(!handle) {
  static std::atomic<int> told{0};
  if(told.fetch_add(1)<64)NBLOG(@"native-metal: %s refused: %@",what,lastError());
  return nil;
 }
 NBArgumentEncoder *encoder=[NBArgumentEncoder new];encoder.handle=handle;
 return (id<MTLArgumentEncoder>)encoder;
}

// Indirect argument buffer layout (_MTLIndirectArgumentBufferLayout SPI): backed directly by metal2vulkan's
// ArgumentBufferLayout via NmbArgumentLayout. Method encodings are copied from _MTLIndirectArgumentBufferLayout.
@interface NBIndirectArgumentLayoutHolder : NSObject
@property(nonatomic) NmbArgumentLayout *handle;
@property(nonatomic,weak) id device;
@property(nonatomic,strong) MTLStructType *structType;
@end
@implementation NBIndirectArgumentLayoutHolder
- (void)dealloc {nmb_argument_layout_release(_handle);}
@end
static char kIabLayoutHolderKey;
static NBIndirectArgumentLayoutHolder *iabHolderOf(id o) {return o?(NBIndirectArgumentLayoutHolder *)objc_getAssociatedObject(o,&kIabLayoutHolderKey):nil;}
static bool collectIndirectStructMembers(MTLStructType *st,uint64_t depth,uint64_t maxDepth,std::deque<std::vector<NmbStructMember>> &arena,
                                         const NmbStructMember **outPtr,size_t *outCount) {
 if(!st || depth>=maxDepth)return false;
 arena.emplace_back();std::vector<NmbStructMember> &vec=arena.back();vec.reserve(st.members.count);
 for(MTLStructMember *m in st.members) {
  if(m.argumentIndex>UINT32_MAX || m.dataType>UINT32_MAX)return false;
  NmbStructMember row{};row.offset=m.offset;row.data_type=(uint32_t)m.dataType;row.argument_index=(uint32_t)m.argumentIndex;
  auto attachPointer=[&](MTLPointerType *ptr)->bool {
   if(!ptr)return true;
   row.pointer_alignment=ptr.alignment;
   if(ptr.elementIsArgumentBuffer) {
    row.flags|=NMB_STRUCT_MEMBER_IS_ARG_BUFFER;
    if(ptr.elementStructType){row.flags|=NMB_STRUCT_MEMBER_HAS_NESTED_STRUCT;return collectIndirectStructMembers(ptr.elementStructType,depth+1,maxDepth,arena,&row.nested_members,&row.nested_count);}
   }
   return true;
  };
  if(m.dataType==MTLDataTypeStruct) {
   row.flags|=NMB_STRUCT_MEMBER_HAS_NESTED_STRUCT;
   if(!collectIndirectStructMembers(m.structType,depth+1,maxDepth,arena,&row.nested_members,&row.nested_count))return false;
  } else if(m.dataType==MTLDataTypeArray) {
   MTLArrayType *arr=m.arrayType;if(!arr||arr.elementType>UINT32_MAX||arr.arrayLength>UINT32_MAX||arr.argumentIndexStride>UINT32_MAX)return false;
   row.element_type=(uint32_t)arr.elementType;row.array_length=(uint32_t)arr.arrayLength;row.stride=arr.stride;row.argument_index_stride=(uint32_t)arr.argumentIndexStride;
   if(arr.elementArrayType)row.flags|=NMB_STRUCT_MEMBER_ARRAY_OF_ARRAYS;
   else if(arr.elementType==MTLDataTypeStruct){row.flags|=NMB_STRUCT_MEMBER_HAS_NESTED_STRUCT;if(!collectIndirectStructMembers(arr.elementStructType,depth+1,maxDepth,arena,&row.nested_members,&row.nested_count))return false;}
   else if(arr.elementType==MTLDataTypePointer && !attachPointer(arr.elementPointerType))return false;
  } else if(m.dataType==MTLDataTypePointer && !attachPointer(m.pointerType))return false;
  vec.push_back(row);
 }
 *outPtr=vec.empty()?nullptr:vec.data();*outCount=vec.size();return true;
}
static MTLStructType *findNestedPointerStruct(MTLStructType *st,uint32_t index,uint64_t depth,uint64_t maxDepth) {
 if(!st || depth>=maxDepth)return nil;
 NSArray<MTLStructMember *> *ms=st.members;
 for(NSInteger k=(NSInteger)ms.count-1;k>=0;k--) {
  MTLStructMember *m=ms[k];if(m.argumentIndex>index)continue;
  const uint32_t rel=index-(uint32_t)m.argumentIndex;
  if(m.dataType==MTLDataTypePointer && rel==0 && m.pointerType.elementIsArgumentBuffer)return m.pointerType.elementStructType;
  if(m.dataType==MTLDataTypeStruct){if(MTLStructType *found=findNestedPointerStruct(m.structType,rel,depth+1,maxDepth))return found;}
  else if(m.dataType==MTLDataTypeArray && m.arrayType) {
   MTLArrayType *arr=m.arrayType;const uint32_t step=(uint32_t)(arr.argumentIndexStride?:1);
   if(arr.elementType==MTLDataTypePointer && arr.elementPointerType.elementIsArgumentBuffer && rel/step<arr.arrayLength)return arr.elementPointerType.elementStructType;
   if(arr.elementType==MTLDataTypeStruct && arr.argumentIndexStride && rel/step<arr.arrayLength)
    if(MTLStructType *found=findNestedPointerStruct(arr.elementStructType,rel%step,depth+1,maxDepth))return found;
  }
 }
 return nil;
}
static id makeIndirectArgumentBufferLayout(id device,NmbArgumentLayout *handle,MTLStructType *structType);
static id iabDevice(id s,SEL) {auto h=iabHolderOf(s);return h?h.device:nil;}
static BOOL iabMatchesFrontEnd(id,SEL) {return YES;}
static NSUInteger iabEncodedLength(id s,SEL) {auto h=iabHolderOf(s);return h&&h.handle?(NSUInteger)nmb_argument_layout_encoded_length(h.handle):0;}
static NSUInteger iabAlignment(id s,SEL) {auto h=iabHolderOf(s);return h&&h.handle?(NSUInteger)nmb_argument_layout_alignment(h.handle):1;}
static NSUInteger iabConstantOffset(id s,SEL,NSUInteger i) {auto h=iabHolderOf(s);return (h&&h.handle&&i<=UINT32_MAX)?(NSUInteger)nmb_argument_layout_constant_offset(h.handle,(uint32_t)i):NSUIntegerMax;}
static id iabBufferLayoutAt(id s,SEL,NSUInteger i) {
 auto h=iabHolderOf(s);if(!h||!h.handle||i>UINT32_MAX)return nil;
 NmbArgumentLayout *nested=nmb_argument_layout_nested(h.handle,(uint32_t)i);
 return nested?makeIndirectArgumentBufferLayout(h.device,nested,findNestedPointerStruct(h.structType,(uint32_t)i,0,nmb_argument_layout_max_nesting())):nil;
}
static uint64_t iabRead(id s,NSUInteger i,uint32_t dt,id<MTLBuffer> b,NSUInteger o) {
 auto h=iabHolderOf(s);
 return (h&&h.handle&&i<=UINT32_MAX&&b&&[(id)b isKindOfClass:[NBBuffer class]])?nmb_argument_layout_read_word(h.handle,(uint32_t)i,dt,[(NBBuffer *)b handle],o):0;
}
static void *iabVirtualAddress(id s,SEL,NSUInteger i,id<MTLBuffer> b,NSUInteger o) {return (void *)(uintptr_t)iabRead(s,i,(uint32_t)MTLDataTypePointer,b,o);}
template<uint32_t DT> static uint64_t iabHandleId(id s,SEL,NSUInteger i,id<MTLBuffer> b,NSUInteger o) {return iabRead(s,i,DT,b,o);}
static constexpr uint32_t kMTLDataTypeDepthStencilState=139; // MTLDataType.h:229 (macOS 26.0; avoids @available / compiler-rt)
static Class indirectArgumentBufferLayoutClass() {
 static Class cls=Nil;static dispatch_once_t once;
 dispatch_once(&once,^{
  Class base=objc_getClass("_MTLIndirectArgumentBufferLayout");if(!base)return;
  cls=objc_allocateClassPair(base,"NBIndirectArgumentBufferLayout",0);if(!cls)return;
  #define IAB_UID(N, T, R) {"uniqueIdentifierFor" N "AtIndex:inIndirectArgumentBuffer:atOffset:",(IMP)iabHandleId<T>,R}
  const struct {const char *sel;IMP imp;bool req;} methods[]={
   {"device",(IMP)iabDevice,true},{"bufferLayoutMatchesFrontEndLayout",(IMP)iabMatchesFrontEnd,true},
   {"encodedLength",(IMP)iabEncodedLength,true},{"alignment",(IMP)iabAlignment,true},
   {"constantOffsetAtIndex:",(IMP)iabConstantOffset,true},{"bufferLayoutForResourceAtIndex:",(IMP)iabBufferLayoutAt,true},
   {"virtualAddressForBufferAtIndex:inIndirectArgumentBuffer:atOffset:",(IMP)iabVirtualAddress,true},
   IAB_UID("Texture",MTLDataTypeTexture,true), IAB_UID("Sampler",MTLDataTypeSampler,true),
   IAB_UID("RenderPipeline",MTLDataTypeRenderPipeline,true), IAB_UID("ComputePipeline",MTLDataTypeComputePipeline,true),
   IAB_UID("IndirectCommandBuffer",MTLDataTypeIndirectCommandBuffer,true), IAB_UID("DepthStencilState",kMTLDataTypeDepthStencilState,false),
   IAB_UID("VisibleFunctionTable",MTLDataTypeVisibleFunctionTable,false), IAB_UID("IntersectionFunctionTable",MTLDataTypeIntersectionFunctionTable,false),
   IAB_UID("PrimitiveAccelerationStructure",MTLDataTypePrimitiveAccelerationStructure,false), IAB_UID("InstanceAccelerationStructure",MTLDataTypeInstanceAccelerationStructure,false),
  };
  #undef IAB_UID
  for(const auto &m:methods) {
   SEL s=sel_registerName(m.sel);Method bm=class_getInstanceMethod(base,s);
   if(bm && class_addMethod(cls,s,m.imp,method_getTypeEncoding(bm)))continue;
   if(m.req){NBLOG(@"native-metal: NBIndirectArgumentBufferLayout missing required selector %s",m.sel);objc_disposeClassPair(cls);cls=Nil;return;}
  }
  objc_registerClassPair(cls);
 });
 return cls;
}
static id makeIndirectArgumentBufferLayout(id device,NmbArgumentLayout *handle,MTLStructType *structType) {
 Class cls=indirectArgumentBufferLayoutClass();if(!cls||!handle){nmb_argument_layout_release(handle);return nil;}
 id inst=[cls new];if(!inst){nmb_argument_layout_release(handle);return nil;}
 NBIndirectArgumentLayoutHolder *holder=[NBIndirectArgumentLayoutHolder new];
 holder.handle=handle;holder.device=device;holder.structType=structType;
 objc_setAssociatedObject(inst,&kIabLayoutHolderKey,holder,OBJC_ASSOCIATION_RETAIN_NONATOMIC);
 // _MTLIndirectArgumentBufferLayout -setStructType:withDevice: reads MTLStructTypeInternal ivars; skip custom NBStructType subclasses.
 Class internalCls=objc_getClass("MTLStructTypeInternal");const SEL setSel=sel_registerName("setStructType:withDevice:");
 if(structType && internalCls && [structType isKindOfClass:internalCls] && [inst respondsToSelector:setSel])
  ((void (*)(id,SEL,id,id))objc_msgSend)(inst,setSel,structType,device);
 return inst;
}

// ---- events and fences ----
@interface NBEvent : NBObject
@property(nonatomic) NmbEvent *handle;
@end
@implementation NBEvent
- (void)dealloc {DetailSpan timing(14,(uintptr_t)_handle);nmb_event_release(_handle);}
@end
@interface NBSharedEvent : NBEvent
@end
static void notified(void *context,uint64_t value);
@implementation NBSharedEvent
- (uint64_t)signaledValue {return nmb_shared_event_value(self.handle);}
- (void)setSignaledValue:(uint64_t)value {nmb_shared_event_set_value(self.handle,value);}
- (BOOL)waitUntilSignaledValue:(uint64_t)value timeoutMS:(uint64_t)milliseconds {BOOL result=nmb_shared_event_wait(self.handle,value,milliseconds);return result;}
// The block runs on the listener's dispatch queue (Metal's contract); the bridge's listener thread only forwards it there.
- (void)notifyListener:(MTLSharedEventListener *)listener atValue:(uint64_t)value block:(MTLSharedEventNotificationBlock)block {
 if(!block)return;
 dispatch_queue_t queue=listener.dispatchQueue?:dispatch_get_global_queue(QOS_CLASS_DEFAULT,0);
 NSArray *job=@[self,queue,[block copy]];
 if(!nmb_shared_event_notify(self.handle,value,notified,(__bridge_retained void *)job)) {
  (void)(__bridge_transfer NSArray *)(__bridge void *)job;
  NBLOG(@"native-metal: notifyListener refused: %@",lastError());
 }
}
// A handle for another process needs a kernel-backed event this bridge does not have yet: refused, never a handle that could not work.
- (MTLSharedEventHandle *)newSharedEventHandle {
 if(gMissing)gMissing("NBSharedEvent","newSharedEventHandle (cross-process)");
 return nil;
}
@end
static void notified(void *context,uint64_t value) {
 NSArray *job=(__bridge_transfer NSArray *)context;
 id<MTLSharedEvent> event=job[0];MTLSharedEventNotificationBlock block=job[2];
 dispatch_async(job[1],^{block(event,value);});
}
@interface NBFence : NBObject
@property(nonatomic) NmbFence *handle;
@end
@implementation NBFence
- (void)dealloc {DetailSpan timing(15,(uintptr_t)_handle);nmb_fence_release(_handle);}
@end

// ---- command buffers and encoders ----
@interface NBQueue : NBObject {
 NBQueuePriorities::Request _priority;
@public
 // Its committed command buffers that have not completed, in commit order (schedpace): the ones a command buffer's scheduling
 // waits behind. A command buffer is listed from its commit to its completion, which removes it.
 std::mutex paceLock;
 std::deque<void *> paceList;
}
@property(nonatomic) NmbQueue *handle;
@property(atomic,strong) dispatch_queue_t completionQueue;   // SPI: where command buffers' handlers run (nil: the runtime's thread)
@end
// Diagnostic, render server only, while /private/var/ngpu/debug/source-race exists when it starts: each small source a command buffer
// samples (a texture over an IOSurface or over a no-copy buffer, at most 1 MiB of rows) is hashed at commit and again at completion.
// One that changed in between was rewritten by its client while the GPU could read it, which puts two frames' rows into one frame
// (garbled labels, the status bar clock). Logged "native-metal: source-race ...", the first 50 of each kind and every 500th.
static const bool gWatchSources=isRenderServer() && access("/private/var/ngpu/debug/source-race",F_OK)==0;
struct WatchedSource {const uint8_t *bytes;size_t length;uint64_t hash;bool surface;uint32_t width,height,row;};
static std::atomic<uint64_t> gSourcesWatched[2],gSourcesRaced[2];
static uint64_t hashSource(const uint8_t *bytes,size_t length) {
 uint64_t hash=1469598103934665603ull,word;size_t at=0;
 for(;at+8<=length;at+=8){memcpy(&word,bytes+at,8);hash=(hash^word)*1099511628211ull;}
 for(;at<length;at++)hash=(hash^bytes[at])*1099511628211ull;
 return hash;
}
// With the texture log on, the 30 commits after /private/var/ngpu/debug/dump-now is touched (its modification time changes;
// the render server may read it but not remove it) list every texture they use in surf/manifest.txt of this process's temporary
// directory, and write the bytes of each IOSurface of at most 1 MiB once, named by the surface's id, the texture's size and
// pixel format and the surface's own size, rows and format: what the client drew, next to how this process reads it.
static void dumpSurfacesOnce(NSSet *textures,NSSet *owners) {
 static std::atomic<int64_t> seen{0};
 static std::atomic<int> left{0};
 static std::mutex lock;
 static NSMutableSet *written;
 struct stat trigger;
 if(stat("/private/var/ngpu/debug/dump-now",&trigger)!=0)return;
 const int64_t stamp=(int64_t)trigger.st_mtimespec.tv_sec*1000000000+trigger.st_mtimespec.tv_nsec;
 if(seen.exchange(stamp)!=stamp)left=30;
 if(left<=0)return;
 left--;
 std::lock_guard<std::mutex> guard(lock);
 if(!written)written=[NSMutableSet new];
 NSString *directory=[NSTemporaryDirectory() stringByAppendingPathComponent:@"surf"];
 [[NSFileManager defaultManager] createDirectoryAtPath:directory withIntermediateDirectories:YES attributes:nil error:nil];
 FILE *manifest=fopen([directory stringByAppendingPathComponent:@"manifest.txt"].fileSystemRepresentation,"a");
 if(manifest)fprintf(manifest,"commit %d: %lu textures\n",30-left.load(),(unsigned long)owners.count);
 for(id object in owners) {
  if(![object isKindOfClass:[NBTexture class]])continue;
  NBTexture *texture=(NBTexture *)object;const NmbTextureDescriptor d=texture.descriptor;IOSurfaceRef surface=texture.surface;
  const uint32_t f=surface?IOSurfaceGetPixelFormat(surface):0;
  char name[200];
  if(surface)snprintf(name,sizeof name,"%u-%llux%llu-f%llu-%zux%zu-r%zu-%c%c%c%c-o%lu",IOSurfaceGetID(surface),(unsigned long long)d.width,
                      (unsigned long long)d.height,(unsigned long long)d.format,IOSurfaceGetWidth(surface),IOSurfaceGetHeight(surface),
                      IOSurfaceGetBytesPerRow(surface),(char)(f>>24),(char)(f>>16),(char)(f>>8),(char)f,(unsigned long)texture.offset);
  else snprintf(name,sizeof name,"texture %llux%llu-f%llu-levels%llu%s",(unsigned long long)d.width,(unsigned long long)d.height,
                (unsigned long long)d.format,(unsigned long long)d.levels,texture.buffer.wrapped?"-nocopy":texture.buffer?"-buffer":"");
  if(manifest)fprintf(manifest,"  %s%s rows %lu offset %lu\n",name,[textures containsObject:texture]?" sampled-or-target":"",
                      (unsigned long)texture.rowBytes,(unsigned long)texture.offset);
  if(!surface && texture.buffer.wrapped && texture.rowBytes) {
   // A texture over a client's memory (a no-copy buffer): its rows as this process reads them, once per place and shape.
   const size_t span=(size_t)texture.rowBytes*(size_t)d.height;
   const uint8_t *start=(const uint8_t *)texture.buffer.wrapped+texture.offset;
   NSString *tag=[NSString stringWithFormat:@"nc-%p-%llux%llu-f%llu-r%lu",start,(unsigned long long)d.width,(unsigned long long)d.height,
                  (unsigned long long)d.format,(unsigned long)texture.rowBytes];
   if(span && span<=(1u<<20) && ![written containsObject:tag]) {
    [written addObject:tag];
    FILE *out=fopen([directory stringByAppendingPathComponent:[tag stringByAppendingString:@".raw"]].fileSystemRepresentation,"wb");
    if(out){fwrite(start,1,span,out);fclose(out);}
   }
   continue;
  }
  const size_t alloc=surface?IOSurfaceGetAllocSize(surface):0;
  NSNumber *key=@(surface?IOSurfaceGetID(surface):0);
  if(!alloc || alloc>(1u<<20) || [written containsObject:key])continue;
  [written addObject:key];
  FILE *out=fopen([directory stringByAppendingPathComponent:[NSString stringWithFormat:@"%s.raw",name]].fileSystemRepresentation,"wb");
  if(!out)continue;
  fwrite(IOSurfaceGetBaseAddress(surface),1,alloc,out);fclose(out);
 }
 if(manifest)fclose(manifest);
}
@interface NBCommandBuffer : NBObject {
@private
 // Consumers may hold @synchronized(commandBuffer) across a completion wait.
 // Scheduling, completion and surface retirement must not acquire that monitor.
 std::mutex _callbackLock;
 std::mutex _surfaceUseLock;
 std::atomic<bool> _schedulingDelivered;
@public
 EncodedWork encodedWork;   // the command buffer's single encoder thread, not global counter deltas
 uint64_t createdUs;
 uint64_t traceNumber;
 uint32_t createCpu,createTid,commitCpu,commitTid;
 BOOL earlyEligible;   // made by the render server's thread: its completed handlers may run at submission (see fireEarly)
 std::vector<WatchedSource> watched;
 std::atomic<uint64_t> holdTicket;   // the display hold its commit took (displayhold), ended once the runtime has submitted it
 bool paceListed,paceHeld;   // in its queue's paceList; submitted, its scheduling held back (schedpace), under the queue's paceLock
 std::atomic<uint64_t> surfaceTicket;   // the kernel's record of the IOSurfaces it uses (surfacesync), ended at its completion
}
@property(nonatomic) NmbCommandBuffer *handle;
@property(nonatomic,strong) NBQueue *queue;
@property(atomic,copy) NSString *encodeFailure;
@property(atomic) BOOL committed,failedLocally;
@property(atomic) BOOL scheduledOnSubmit;
@property(atomic) BOOL submitted;   // the runtime has been given the commit (the encoding thread's half of it, -submit)
@property(nonatomic) uint64_t committedUs;
@property(nonatomic) uint32_t commitIndex;
@property(nonatomic,strong) NSMutableArray *scheduledHandlers,*completedHandlers;
@property(nonatomic,strong) NSMutableArray *encodedSignals;
@property(nonatomic,strong) NSMutableArray *completionWaiters;
@property(nonatomic) BOOL completionDelivered;   // protected with completionWaiters by _callbackLock
@property(nonatomic,strong) NSMutableSet *surfaces;
@property(nonatomic,strong) NSMutableArray *surfacesInUse;   // counted in use from commit to completion (macOS compositor, in-place video)
// Of those, the textures it may write (attachments, blits, shader-writable textures and resources used for writing): surfacesync.
@property(nonatomic,strong) NSMutableSet *writtenSurfaces;
// Runtime handles retain GPU storage, but only the Objective-C owner retains
// a no-copy deallocator, its memory owner and texture/heap ancestry.
@property(nonatomic,strong) NSMutableSet *resourceOwners;
// Adds a resource a command names to resourceOwners, and holds it against a discard until the command buffer completed or went
// (purgeHold:). Called on the thread that makes the call, before the command reaches the runtime.
- (void)own:(id)resource;
// The sampled sources watched for a rewrite while the GPU could read them (gWatchSources), kept alive until completion.
@property(nonatomic,strong) NSMutableSet *sampled;
- (void)watchTexture:(NBTexture *)texture;
@property(nonatomic,strong) dispatch_group_t handlers;
@property(nonatomic,strong) dispatch_group_t schedulingHandlers;
// NATIVE_METAL_DUMP_CB: the textures this command buffer wrote, met while it was encoded (dumpTargets), the render pass's attachments
// waiting for their encoder (dumpPending), how many passes and kernels it encoded so far, and whether it is the plugin's own readback.
@property(nonatomic,strong) NSMutableArray *dumpTargets,*dumpPending;
@property(nonatomic,strong) NSMutableArray *dumpPassReads;
@property(nonatomic) uint64_t dumpAppIndex;
@property(nonatomic) uint32_t dumpPasses,dumpKernels;
@property(nonatomic) BOOL dumpReadback,dumpCapture;
@property(nonatomic,strong) NBTexture *wallpaperOutput;
@property(nonatomic,strong) NSMutableArray<NSString *> *dumpLog;   // its passes and first draws, as encoded (NBEncoder dumpDraw:)
- (void)refuse:(NSString *)what;
- (void)deliverScheduled;
@end
// Diagnostic isolation: a completed wallpaper output remains visible while later
// commands stay committed but unscheduled. PosterBoard is the manager, not a renderer.
static bool freezeWallpaperOn() {
 static const bool enabled=[] {
  const char *value=getenv("NATIVE_METAL_FREEZE_WALLPAPER"),*name=getprogname();
  return value && !strcmp(value,"1") && name && strstr(name,"Poster") && strcmp(name,"PosterBoard");
 }();
 return enabled;
}
// Serializes admission with the completion transition. Recursive because an empty
// or immediately completed runtime commit may deliver its callback on this thread.
static std::recursive_mutex gWallpaperLock;
static uint64_t gWallpaperFrozenCommand,gWallpaperFrozenAt,gWallpaperAllowed,gWallpaperParked;
static NBTexture *gWallpaperFrozenOutput;
struct SingleSampleCopy {
 NmbTexture *source,*destination;
 uint64_t sourceLevel,sourceSlice,destinationLevel,destinationSlice;
 std::array<uint64_t,3> sourceOrigin,destinationOrigin,size;
};
@interface NBEncoder : NBObject
@property(nonatomic) NmbEncoder *handle;
@property(nonatomic,strong) NBCommandBuffer *commandBuffer;
@property(nonatomic) std::vector<SingleSampleCopy> resolveCopies;
@property(nonatomic,strong) NSMutableArray *dumpEntries;   // its NATIVE_METAL_DUMP_CB targets, given its label at endEncoding
// NATIVE_METAL_DUMP_CB: what is bound (stage << 8 | index: an [buffer, offset] pair or the bytes), the pipeline and depth/stencil state
// set, and how many draws so far.
@property(nonatomic,strong) NSMutableDictionary *dumpBound;
@property(nonatomic,strong) id dumpPipeline,dumpDepth;
@property(nonatomic) uint32_t dumpDraws;
@property(nonatomic,strong) NSMutableArray *dumpRuns;
@property(nonatomic) uint32_t drawIndex;   // this encoder's draws so far, for NATIVE_METAL_SKIP_DRAWS   // [pipeline info, depth info, first draw, count] for each run of draws with one state
- (void)noteState:(uint32_t)kind key:(uint32_t)key object:(const void *)object value:(uint64_t)value;
- (void)noteDraw;
- (void)use:(id<MTLResource>)resource usage:(MTLResourceUsage)usage stages:(uint64_t)stages;
- (void)useHeap:(id<MTLHeap>)heap stagesRaw:(uint64_t)stages;
- (void)execute:(id<MTLIndirectCommandBuffer>)icb start:(NSUInteger)start count:(NSUInteger)count range:(id<MTLBuffer>)range offset:(NSUInteger)offset;
@end
// The runtime heap of a heap object (NBHeap is declared with the heaps, after the encoders); null for a foreign one.
static NmbHeap *heapHandle(id heap);
// NATIVE_METAL_DUMP_CB=FIRST[:COUNT]: the app's command buffers FIRST..FIRST+COUNT-1 (counted from 1, the plugin's own readbacks left
// out) have what they rendered read back after them, by a command buffer of the plugin's own on the same queue: every render pass's
// attachments and every texture a kernel could write, in the order first met. For each, standard error gets its channels' minimum,
// maximum and mean, its NaNs and infinities, and a 32x8 grid of brightness ('.' exactly black, 0-9, '+' above 1, '!' a NaN), from 64
// rows spread down it: where a frame goes black or wrong, the first texture that does names the pass.
static std::atomic<uint64_t> gAppCommits;
// /private/var/ngpu/debug/dump-cb-now, for a process already running (the render server takes no environment of ours): while the file
// is there when the process starts, pipelines and depth states keep their descriptions, and each change of its modification time
// (looked at as command buffers are made, at most every 50 ms) dumps the next command buffers as NATIVE_METAL_DUMP_CB's, as many as
// the file's first number says (default 20), every draw and blit written, standard error appended to dump-cb.txt in the process's
// temporary directory from the first change on. A daemon's frame at a moment picked from outside: a gesture held mid-way.
static std::atomic<uint64_t> gDumpNowFirst,gDumpNowCount;
// NATIVE_METAL_DUMP_NOW=1 arms it too, for a process the file was not there for as it started (the file then triggers alone).
static bool dumpNowArmed() {
 static const bool armed=access("/private/var/ngpu/debug/dump-cb-now",F_OK)==0 || getenv("NATIVE_METAL_DUMP_NOW")!=nullptr;
 return armed;
}
static std::pair<uint32_t,uint32_t> dumpRange() {
 static const std::pair<uint32_t,uint32_t> range=[]{
  unsigned first=0,count=0;const char *v=getenv("NATIVE_METAL_DUMP_CB");
  if(v && sscanf(v,"%u:%u",&first,&count)>=1)return std::make_pair((uint32_t)first,(uint32_t)(count?count:1));
  return std::make_pair(0u,0u);
 }();
 if(range.first || !dumpNowArmed())return range;
 return std::make_pair((uint32_t)gDumpNowFirst.load(),(uint32_t)gDumpNowCount.load());
}
// Whether pipelines and depth states keep the descriptions the dump writes: a range from the environment, or dump-cb-now armed.
static bool dumpDescribes() {return dumpRange().first || dumpNowArmed();}
// dump-cb-now's poll, as a command buffer is made: a new modification time (the first look only notes it) dumps the app's command
// buffers from the fourth after the last committed on, as many as the file's first number (default 20).
static void dumpNowPoll() {
 if(!dumpNowArmed())return;
 static std::atomic<uint64_t> lastCheck,lastStamp;
 const uint64_t now=clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
 uint64_t last=lastCheck.load();
 if(now-last<50000000ull || !lastCheck.compare_exchange_strong(last,now))return;
 struct stat trigger;
 if(stat("/private/var/ngpu/debug/dump-cb-now",&trigger)!=0)return;
 const uint64_t stamp=(uint64_t)trigger.st_mtimespec.tv_sec*1000000000ull+(uint64_t)trigger.st_mtimespec.tv_nsec;
 const uint64_t before=lastStamp.exchange(stamp);
 if(!before || before==stamp)return;
 unsigned count=20;
 if(FILE *f=fopen("/private/var/ngpu/debug/dump-cb-now","r")){if(fscanf(f,"%u",&count)!=1 || !count)count=20;fclose(f);}
 static std::once_flag redirected;
 std::call_once(redirected,[]{
  // Under NATIVE_METAL_TIMING standard error is where the timing report goes (the kernel's console for the render server): it stays.
  if(getenv("NATIVE_METAL_TIMING"))return;
  NSString *path=[NSTemporaryDirectory() stringByAppendingPathComponent:@"dump-cb.txt"];
  if(freopen(path.fileSystemRepresentation,"a",stderr))setvbuf(stderr,nullptr,_IOLBF,0);
 });
 const uint64_t first=gAppCommits.load()+4;
 fprintf(stderr,"native-metal dump-cb-now: command buffers %llu..%llu\n",(unsigned long long)first,(unsigned long long)(first+count-1));
 gDumpNowCount=count;gDumpNowFirst=first;
}
// A texture in the dump's lines: its object (t and the address's bits), the IOSurface's id, seed and use (u1: in use) and the rotation
// of one over a surface, and the texture a view is of.
static NSString *dumpName(id texture) {
 if(![texture isKindOfClass:[NBTexture class]])return texture?@"foreign":@"nil";
 NBTexture *t=texture;const NmbTextureDescriptor d=t.descriptor;
 NSMutableString *s=[NSMutableString stringWithFormat:@"t%llx",(unsigned long long)(((uintptr_t)(__bridge void *)t>>4)&0xffffff)];
 if(t.surface)[s appendFormat:@" s%u q%u u%d",IOSurfaceGetID(t.surface),IOSurfaceGetSeed(t.surface),IOSurfaceIsInUse(t.surface)?1:0];
 if(d.rotation)[s appendFormat:@" rot%llu",(unsigned long long)d.rotation];
 if(d.framebuffer_only)[s appendString:@" fbonly"];
 if(t.parent)[s appendFormat:@" view-of %@",dumpName(t.parent)];
 return s;
}
// Whether a command buffer being encoded now may be one to dump: its number is not known until it commits, and others may commit first.
static bool dumpMaybe(NBCommandBuffer *commandBuffer) {
 const auto range=dumpRange();
 if(!range.first || commandBuffer.dumpReadback)return false;
 if(commandBuffer.dumpCapture)return true;
 const uint64_t next=gAppCommits.load()+1;
 const bool capture=next+16>=range.first && next<(uint64_t)range.first+range.second;
 // Keep a selected buffer's complete encoding when other buffers commit before it.
 if(capture)commandBuffer.dumpCapture=YES;
 return capture;
}
static bool dumpAtPassEnd() {
 static const bool enabled=getenv("NATIVE_METAL_DUMP_PASS")!=nullptr;
 return enabled;
}
static void dumpPassSnapshot(NBCommandBuffer *commands,NSArray *targets);
// A line of the command buffer's NATIVE_METAL_DUMP_CB log (its passes, first draws and their state), printed before its readback.
// NATIVE_METAL_DUMP_ONLY=1: only the NATIVE_METAL_DUMP_IMAGE targets are read back and written, with no log, so a long range of
// command buffers (a small texture over hundreds of frames) costs little.
static bool dumpOnly() {static const bool only=getenv("NATIVE_METAL_DUMP_ONLY")!=nullptr;return only;}
static void dumpLine(NBCommandBuffer *commandBuffer,NSString *line) {
 if(dumpOnly() || !dumpMaybe(commandBuffer))return;
 if(!commandBuffer.dumpLog)commandBuffer.dumpLog=[NSMutableArray array];
 if(commandBuffer.dumpLog.count<20000)[commandBuffer.dumpLog addObject:line];
}
// The first 16 words of bound data as floats (NATIVE_METAL_DUMP_WORDS=N: N of them), and how many of its first 256 words are zero
// or NaN.
static NSString *dumpWords(const uint8_t *p,size_t n) {
 static const size_t words=[]{const char *v=getenv("NATIVE_METAL_DUMP_WORDS");return v && atoi(v)>0?size_t(atoi(v)):size_t(16);}();
 NSMutableString *s=[NSMutableString string];
 for(size_t i=0;i<std::min<size_t>(n/4,words);i++){float f;memcpy(&f,p+4*i,4);[s appendFormat:@" %.4g",f];}
 [s appendString:@" hex"];
 for(size_t i=0;i<std::min<size_t>(n/4,words);i++){uint32_t v;memcpy(&v,p+4*i,4);[s appendFormat:@" %08x",v];}
 size_t zero=0,nan=0;const size_t all=std::min<size_t>(n/4,256);
 for(size_t i=0;i<all;i++){uint32_t w;memcpy(&w,p+4*i,4);float f;memcpy(&f,&w,4);zero+=!w;nan+=std::isnan(f);}
 [s appendFormat:@" (of %zu words %zu zero, %zu NaN)",all,zero,nan];
 return s;
}
// NATIVE_METAL_DUMP_DRAWS=FIRST:LAST: which draws of each pass (counted from 1) are written in full, with the state set before them
// (default the first 6).
static bool dumpShown(uint32_t draw) {
 static const std::pair<unsigned,unsigned> shown=[]{
  unsigned first=1,last=6;const char *v=getenv("NATIVE_METAL_DUMP_DRAWS");
  if(v && sscanf(v,"%u:%u",&first,&last)!=2){first=1;last=6;}
  return std::make_pair(first,last);
 }();
 return dumpNowArmed() || (draw>=shown.first && draw<=shown.second);
}
// NATIVE_METAL_DUMP_DRAWS_MATCH=TEXT: also every draw whose pipeline's description holds TEXT (renderDumpInfo, e.g. "c5=f92b" for
// the pipelines that blend into color 5), whatever its number.
static bool dumpMatched(NSString *pipeline) {
 static NSString *const text=[]{const char *v=getenv("NATIVE_METAL_DUMP_DRAWS_MATCH");return v?@(v):nil;}();
 return text.length && [pipeline containsString:text];
}
static void dumpNote(NBCommandBuffer *commandBuffer,NSMutableArray *into,id texture,NSUInteger level,NSUInteger slice,NSString *where) {
 if(!texture || ![texture isKindOfClass:[NBTexture class]])return;
 if(!dumpAtPassEnd())for(NSDictionary *seen in commandBuffer.dumpTargets)
  if(seen[@"texture"]==texture && [seen[@"level"] unsignedIntegerValue]==level && [seen[@"slice"] unsignedIntegerValue]==slice)return;
 for(NSDictionary *seen in commandBuffer.dumpPending)
  if(seen[@"texture"]==texture && [seen[@"level"] unsignedIntegerValue]==level && [seen[@"slice"] unsignedIntegerValue]==slice)return;
 [into addObject:[NSMutableDictionary dictionaryWithDictionary:@{@"texture":texture,@"level":@(level),@"slice":@(slice),@"where":where}]];
}
// The encoding thread, in the render server: the runtime's half of each encoder call -- binding, draws, the end of a pass, an encoder's
// making and a command buffer's submission -- runs on a thread of the process's own, in the order the calls were made, and the caller
// goes on once it has recorded the call. The render server's display thread spent most of a frame in the runtime (a home-screen drag:
// about 60% of a thread busy 90% of the time); split, CoreAnimation's own encoding and the runtime's run on two cores at once (the
// display thread at 34%, the drag 10% faster on as many cycles a frame). What reads a command buffer's state back -- a wait, its status,
// the in-flight use of a resource -- first lets the thread catch up (encodeDrain). Other processes keep each call on the caller's
// thread: where the runtime is nearly all a thread's work the split only adds its cost (GFXBench's Driver Overhead 2: 12% fewer frames
// on 40% more CPU a frame). Switches read when a process starts: /private/var/ngpu/debug/encode-thread puts every process on one,
// no-encode-thread none. Decided at the first call, after the host has said whether this is the render server.
static bool encodeThreadOn() {
 static const bool on=access("/private/var/ngpu/debug/no-encode-thread",F_OK)!=0 &&
                      (isRenderServer() || access("/private/var/ngpu/debug/encode-thread",F_OK)==0);
 return on;
}
// One thread of its own runs the work, in batches a calling thread hands over at 64 calls, at an encoder's end, at a commit and before a
// wait: a dispatch queue took a call at a time and woke one of the pool's threads for each, a cost above a cheap call's own (GFXBench's
// Driver Overhead 2 drew 16% fewer frames on 60% more CPU a frame), and spread the work over half a dozen threads.
// A call is a C++ closure (it holds what it uses as the call made it; an object strongly, `self` too) moved into its batch's own memory
// and run and destroyed there: a block per call cost a heap copy, the block runtime and a free on the other thread (6% of the thread's
// busy time in an App Library swipe went to releasing a batch's blocks). Batches go back to the calling side to be filled again.
class EncodeBatch {
 struct Chunk {std::unique_ptr<uint8_t[]> bytes;size_t capacity=0,used=0;};
 struct Header {void (*run)(void *closure);size_t size;};
 static constexpr size_t kAlign=16,kChunk=16384;
 static constexpr size_t rounded(size_t n) {return (n+kAlign-1)&~(kAlign-1);}
 std::vector<Chunk> chunks;
 size_t at=0;
public:
 uint64_t serial=0,enqueuedUs=0;
 size_t count=0;
 template<class F> void add(F &&work) {
  using Closure=std::decay_t<F>;
  static_assert(alignof(Closure)<=kAlign,"an encoder call's closure is aligned beyond its batch's slots");
  const size_t need=rounded(sizeof(Header))+rounded(sizeof(Closure));
  while(at<chunks.size() && chunks[at].used+need>chunks[at].capacity)at++;
  if(at==chunks.size()) {
   static_assert(kAlign<=__STDCPP_DEFAULT_NEW_ALIGNMENT__,"operator new aligns a chunk for its slots");
   Chunk chunk;chunk.capacity=std::max(kChunk,need);chunk.bytes.reset(new uint8_t[chunk.capacity]);
   chunks.push_back(std::move(chunk));
  }
  Chunk &chunk=chunks[at];
  uint8_t *slot=chunk.bytes.get()+chunk.used;chunk.used+=need;count++;
  new(slot) Header{[](void *closure){Closure &call=*static_cast<Closure *>(closure);call();call.~Closure();},need};
  new(slot+rounded(sizeof(Header))) Closure(std::forward<F>(work));
 }
 // Each call in the order added, each destroyed once it ran; the batch is empty after.
 void run() {
  for(Chunk &chunk:chunks) {
   for(size_t offset=0;offset<chunk.used;) {
    const Header &header=*reinterpret_cast<const Header *>(chunk.bytes.get()+offset);
    header.run(chunk.bytes.get()+offset+rounded(sizeof(Header)));
    offset+=header.size;
   }
   chunk.used=0;
  }
  at=0;count=0;
 }
};
// The thread signals `idle` only while a drain waits and is woken through `work` only while it sleeps (both under `lock`, so no
// wake-up is lost): in WindowServer a broadcast after every batch and a signal for every hand-over were 20 of the thread's 89 busy
// samples (psynch_cvbroad, cvsignal, mutexdrop), and each broadcast to the waiting compositor thread preempted this one.
struct EncodeThread {
 std::mutex lock;
 std::condition_variable work,idle;
 std::deque<EncodeBatch *> batches;
 std::vector<EncodeBatch *> spare;
 uint64_t queued=0,done=0;
 unsigned drains=0;      // threads in encodeDrain's wait
 bool sleeping=false;    // the thread is in its wait for work
};
static thread_local bool tOnEncodeThread;
static thread_local EncodeBatch *tBatch;
// The encoding thread does the render server's frame work for CoreAnimation's render thread, so it runs at that thread's scheduling
// policy and priority, as the work would on the render thread itself. Created at user-interactive QoS, it is a timeshare thread whose
// priority decayed under its own load (47 to 37 in untagged-102cb4a069) and then waited runnable behind other P-core work: 53 of 78
// samples during encoding calls of 30 ms or more were on a run queue. The first CoreAnimation thread that makes a command buffer is the
// reference; a timeshare reference leaves the encoding thread as it is.
static std::atomic<pthread_t> gEncodeReference{nullptr};
// DroidVM (iPadOS 27): in the render server (isRenderServer: backboardd), and in any process while /private/var/ngpu/debug/encode-priority
// exists, the thread runs round-robin at a fixed priority instead (the file's number; 54, CoreAnimation's frame-info and completion
// threads', without one): backboardd clamps the user-interactive QoS to 37-46, below every app's and SpringBoard's main thread (47),
// while CoreAnimation's display thread waits on it for each frame (render-server thread 55), and CoreAnimation's threads are not set
// through pthread scheduling (copying the first caller's policy gave 31), so the reference above most likely leaves it as it is. As an app
// opened, those main threads took the CPU and the encode thread sat runnable a quarter of the time (11-06). Same boot, alternating A/B,
// 3 pairs of six transitions, the switch in every process: intervals over 33 ms per 100 frames 21/5/24/26/14 -> 7/2/3/7/5, but the app
// switcher 3.6 -> 10.8, apps' encode threads above their own main threads -- so by default only the render server's.
// macOS: WindowServer's compositor thread (ws_main_thread, priority 79) waits in commitAndWaitUntilSubmitted -> encodeDrain for every
// batch (there is no display hold natively), while this thread ran at the user-interactive QoS's 37-63: the reference above leaves it
// as it is. So WindowServer's runs at 79 without a file.
// /private/var/ngpu/debug/no-encode-priority keeps the QoS and the reference everywhere. Decided as the thread is made (the first
// batch), after the host has said whether this is the render server.
static bool encodePriorityWanted() {
 if(access("/private/var/ngpu/debug/no-encode-priority",F_OK)==0)return false;
 if(access("/private/var/ngpu/debug/encode-priority",F_OK)==0)return true;
 return isRenderServer();
}
static bool gEncodePriority;
static int gEncodePolicy=SCHED_RR;static sched_param gEncodeParam={};
static std::atomic<int> gEncodePriorityStatus{-1};
struct RenderSchedulingHost {
 using Thread=thread_t;
 struct Policy {
  bool realtime=false;
  thread_time_constraint_policy_data_t time{};
  thread_extended_policy_data_t extended{};
  thread_precedence_policy_data_t precedence{};
 };
 static Thread current(){return mach_thread_self();}
 static void release(Thread thread){mach_port_deallocate(mach_task_self(),thread);}
 static bool alive(Thread thread){mach_port_type_t type=0;return mach_port_type(mach_task_self(),thread,&type)==KERN_SUCCESS && (type&MACH_PORT_TYPE_SEND);}
 static bool capture(pthread_t reference,Policy &p) {
  const thread_t thread=pthread_mach_thread_np(reference);
  if(thread==MACH_PORT_NULL)return false;
  boolean_t def=FALSE;mach_msg_type_number_t count=THREAD_TIME_CONSTRAINT_POLICY_COUNT;
  if(thread_policy_get(thread,THREAD_TIME_CONSTRAINT_POLICY,(thread_policy_t)&p.time,&count,&def)==KERN_SUCCESS && !def && p.time.period && p.time.computation){p.realtime=true;return true;}
  int scheduling=SCHED_OTHER;sched_param param{};
  if(pthread_getschedparam(reference,&scheduling,&param) || scheduling==SCHED_OTHER)return false;
  count=THREAD_EXTENDED_POLICY_COUNT;def=FALSE;
  if(thread_policy_get(thread,THREAD_EXTENDED_POLICY,(thread_policy_t)&p.extended,&count,&def)!=KERN_SUCCESS)return false;
  count=THREAD_PRECEDENCE_POLICY_COUNT;def=FALSE;
  return thread_policy_get(thread,THREAD_PRECEDENCE_POLICY,(thread_policy_t)&p.precedence,&count,&def)==KERN_SUCCESS;
 }
 static bool apply(Thread thread,const Policy &p) {
  if(p.realtime)return thread_policy_set(thread,THREAD_TIME_CONSTRAINT_POLICY,(thread_policy_t)&p.time,THREAD_TIME_CONSTRAINT_POLICY_COUNT)==KERN_SUCCESS;
  thread_extended_policy_data_t oldExtended{};thread_precedence_policy_data_t oldPrecedence{};
  mach_msg_type_number_t count=THREAD_EXTENDED_POLICY_COUNT;boolean_t def=FALSE;
  if(thread_policy_get(thread,THREAD_EXTENDED_POLICY,(thread_policy_t)&oldExtended,&count,&def)!=KERN_SUCCESS)return false;
  count=THREAD_PRECEDENCE_POLICY_COUNT;def=FALSE;
  if(thread_policy_get(thread,THREAD_PRECEDENCE_POLICY,(thread_policy_t)&oldPrecedence,&count,&def)!=KERN_SUCCESS)return false;
  if(thread_policy_set(thread,THREAD_EXTENDED_POLICY,(thread_policy_t)&p.extended,THREAD_EXTENDED_POLICY_COUNT)!=KERN_SUCCESS)return false;
  if(thread_policy_set(thread,THREAD_PRECEDENCE_POLICY,(thread_policy_t)&p.precedence,THREAD_PRECEDENCE_POLICY_COUNT)==KERN_SUCCESS)return true;
  (void)thread_policy_set(thread,THREAD_EXTENDED_POLICY,(thread_policy_t)&oldExtended,THREAD_EXTENDED_POLICY_COUNT);
  (void)thread_policy_set(thread,THREAD_PRECEDENCE_POLICY,(thread_policy_t)&oldPrecedence,THREAD_PRECEDENCE_POLICY_COUNT);
  return false;
 }
};
static render_scheduling::Workers<RenderSchedulingHost> &renderWorkers() {
 static auto *workers=new render_scheduling::Workers<RenderSchedulingHost>;
 return *workers;
}
static void encodeAdoptReference() {
 static bool adopted=false;
 if(adopted)return;
 const pthread_t reference=gEncodeReference.load(std::memory_order_acquire);
 if(!reference)return;
 adopted=true;
 const thread_t refMach=pthread_mach_thread_np(reference);
 if(refMach!=MACH_PORT_NULL) {
  thread_time_constraint_policy_data_t tc{};
  mach_msg_type_number_t count=THREAD_TIME_CONSTRAINT_POLICY_COUNT;
  boolean_t getDefault=FALSE;
  if(thread_policy_get(refMach,THREAD_TIME_CONSTRAINT_POLICY,(thread_policy_t)&tc,&count,&getDefault)==KERN_SUCCESS &&
     !getDefault && tc.period>0 && tc.computation>0) {
   if(thread_policy_set(mach_thread_self(),THREAD_TIME_CONSTRAINT_POLICY,(thread_policy_t)&tc,
                        THREAD_TIME_CONSTRAINT_POLICY_COUNT)==KERN_SUCCESS)
    return;
  }
 }
 int policy=SCHED_OTHER;sched_param param{};
 if(pthread_getschedparam(reference,&policy,&param) || policy==SCHED_OTHER)return;
 (void)pthread_setschedparam(pthread_self(),policy,&param);
}
static EncodeThread &encodeThread() {
 static EncodeThread *thread=[]{
  EncodeThread *t=new EncodeThread;
  pthread_t id;pthread_attr_t attr;pthread_attr_init(&attr);
  gEncodePriority=encodePriorityWanted();
  if(gEncodePriority) {
   gEncodeParam.sched_priority=kMacOS && isRenderServer()?79:54;
   if(FILE *f=fopen("/private/var/ngpu/debug/encode-priority","r")){int p=0;if(fscanf(f,"%d",&p)==1 && p>0 && p<128)gEncodeParam.sched_priority=p;fclose(f);}
  } else pthread_attr_set_qos_class_np(&attr,QOS_CLASS_USER_INTERACTIVE,0);
  pthread_create(&id,&attr,[](void *arg)->void * {
   EncodeThread &t=*(EncodeThread *)arg;tOnEncodeThread=true;
   pthread_setname_np("native-metal-encode");traceThread(2);
   if(gEncodePriority)gEncodePriorityStatus=pthread_setschedparam(pthread_self(),gEncodePolicy,&gEncodeParam);
   std::unique_lock<std::mutex> lock(t.lock);
   for(;;) {
    t.sleeping=true;t.work.wait(lock,[&]{return !t.batches.empty();});t.sleeping=false;
    EncodeBatch *batch=t.batches.front();t.batches.pop_front();
    const uint32_t depth=(uint32_t)t.batches.size(),tasks=(uint32_t)batch->count;
    lock.unlock();tEncodeBatchId=batch->serial;
    if(gEncodePriority){static bool said;if(!said){said=true;NBLOG(@"native-metal: encode thread policy %d priority %d: %d",gEncodePolicy,gEncodeParam.sched_priority,gEncodePriorityStatus.load());}}
    else encodeAdoptReference();
    renderWorkers().adopt(pthread_self());
    batchStage(batch->serial,2,batch->enqueuedUs,tasks,depth);
    const uint64_t cpuBefore=traceWanted()?threadCpuUs():0;
    @autoreleasepool {batch->run();}
    batchStage(batch->serial,3,batch->enqueuedUs,tasks,depth,traceWanted()?(uint32_t)(threadCpuUs()-cpuBefore):0);tEncodeBatchId=0;
    lock.lock();t.spare.push_back(batch);t.done++;if(t.drains)t.idle.notify_all();
   }
   return nullptr;
  },t);
  pthread_attr_destroy(&attr);
  return t;
 }();
 return *thread;
}
static bool onEncodeQueue() {return tOnEncodeThread;}
static void encodeFlush() {
 if(!tBatch || !tBatch->count)return;
 EncodeThread &t=encodeThread();
 uint64_t serial,queuedUs;uint32_t tasks,depth;bool wake;
 {std::lock_guard<std::mutex> lock(t.lock);
  tBatch->serial=serial=++t.queued;tBatch->enqueuedUs=queuedUs=traceWanted()?nowUs():0;
  tasks=(uint32_t)tBatch->count;depth=(uint32_t)t.batches.size();
  t.batches.push_back(tBatch);tBatch=nullptr;wake=t.sleeping;
 }
 batchStage(serial,1,queuedUs,tasks,depth);
 if(wake)t.work.notify_one();
}
// A closure takes what it uses by value (C arrays as std::array) or strongly (the objects whose handles it passes), as the call made it.
template<class F> static void encodeLaterRaw(F &&work) {
 if(!encodeThreadOn() || onEncodeQueue()){work();return;}
 if(!tBatch) {
  EncodeThread &t=encodeThread();
  {std::lock_guard<std::mutex> lock(t.lock);if(!t.spare.empty()){tBatch=t.spare.back();t.spare.pop_back();}}
  if(!tBatch)tBatch=new EncodeBatch;
 }
 tBatch->add(std::forward<F>(work));
 if(tBatch->count>=64)encodeFlush();
}
static void encodeDrain() {
 if(!encodeThreadOn() || onEncodeQueue())return;
 encodeFlush();
 EncodeThread &t=encodeThread();
 std::unique_lock<std::mutex> lock(t.lock);
 const uint64_t target=t.queued;
 t.drains++;t.idle.wait(lock,[&]{return t.done>=target;});t.drains--;
}
template<class F> struct TracedEncodeCall {
 std::optional<F> work;const char *label;uint32_t line;uint64_t id,command,parent,queued;
 void operator()() {
  DetailCommandScope scope(command);const uint64_t began=nowUs();
  (*work)();const uint64_t ran=nowUs();
  if(ran-began>=250) {
   detailDefinition((uintptr_t)label,label);
   detailPoint(id,1,2,command,tEncodeBatchId,(uintptr_t)label,began,parent,queued,line,ran);
  }
  const uint64_t releasing=nowUs();work.reset();
  const uint64_t released=nowUs();
  if(released-releasing>=250)detailPoint(id,2,2,command,tEncodeBatchId,(uintptr_t)label,releasing,parent,queued,line,released);
 }
};
template<class F> static void encodeLater(F &&work,const char *label,uint32_t line,uint64_t command) {
 if(!traceWanted()){encodeLaterRaw(std::forward<F>(work));return;}
 using Closure=std::decay_t<F>;
 encodeLaterRaw(TracedEncodeCall<Closure>{std::optional<Closure>(std::forward<F>(work)),label,line,
                ++gDetailSequence,command,0,nowUs()});
}
#define ENCODE_CALL(...) encodeLater(__VA_ARGS__,__func__,__LINE__,traceWanted()?encodeCommandOf(self):0)
#define ENCODE(...) ENCODE_CALL([=]{__VA_ARGS__;})
// The display hold of the DroidVM board's virtio GPU (its DroidVMVirtioGpu3D.cpp hold(), an op past DroidVMVirtgpuABI.h's through
// NativeAdreno's tunnel). CoreAnimation's commitAndWaitUntilSubmitted waits until the work is submitted, which with the encoding
// thread means until the thread has translated the frame's last calls: a page swipe at 2048x2732 held the render server's display
// thread there a quarter of its time (CA's own work and the thread's then add up instead of overlapping), 90 frames a second of
// 120. With a hold the commit returns at once: it takes a hold, which the kernel's display waits for before the swap made after it
// is shown (then for the work submitted by then), and the runtime's scheduling of the work ends it. Only the render server, whose
// swaps the board's display shows; /private/var/ngpu/debug/no-display-hold turns it off (read when the process starts).
namespace displayhold {
using CallFn=int (*)(unsigned,uint32_t,const void *,size_t,void *,size_t *);
static constexpr uint32_t kSelector=17;
struct AbiIn {uint64_t ticket;uint32_t op,reserved;};
struct AbiOut {uint64_t ticket;};
static CallFn gCall;
static unsigned gConnection;
static std::atomic<uint64_t> gTicketed{0},gSync{0};
// op: 0 take (ticket==0) or end (ticket!=0), 1 abandon, 2 noteSync.
static uint64_t call(uint64_t ticket,uint32_t op=0) {
 if(!gCall || !gConnection)return 0;
 const AbiIn in{ticket,op,0};
 AbiOut out{};size_t size=sizeof out;
 return gCall(gConnection,kSelector,&in,sizeof in,&out,&size)==0?out.ticket:0;
}
static bool available() {
 static const bool ok=[]{
  if(!encodeThreadOn() || !isRenderServer())return false;
  void *iokit=dlopen("/System/Library/Frameworks/IOKit.framework/IOKit",RTLD_NOW|RTLD_LOCAL);if(!iokit)return false;
  auto matching=(CFMutableDictionaryRef (*)(const char *))dlsym(iokit,"IOServiceMatching");
  auto service=(unsigned (*)(unsigned,CFDictionaryRef))dlsym(iokit,"IOServiceGetMatchingService");
  auto open=(int (*)(unsigned,unsigned,uint32_t,unsigned *))dlsym(iokit,"IOServiceOpen");
  auto close=(int (*)(unsigned))dlsym(iokit,"IOServiceClose");
  auto release=(int (*)(unsigned))dlsym(iokit,"IOObjectRelease");
  gCall=(CallFn)dlsym(iokit,"IOConnectCallStructMethod");
  if(!matching || !service || !open || !close || !release || !gCall)return false;
  const unsigned accelerator=service(0,matching("AGXAccelerator"));if(!accelerator)return false;
  const int status=open(accelerator,mach_task_self(),0x4148u,&gConnection);release(accelerator);
  if(status)return false;
  const uint64_t ticket=call(0,0);
  if(!ticket){close(gConnection);gConnection=0;return false;}
  call(ticket,1);
  NSLog(@"native-metal: commits return before submission (display holds, selector %u)",kSelector);
  return true;
 }();
 return ok;
}
// Only a display thread's commits (iPadOS com.apple.coreanimation.display.*, macOS WindowServer ws_main_thread / main thread);
// the render server's other work waits as Metal says.
static bool displayThread() {
 static thread_local int answer=-1;
 if(answer<0){
  char name[64]={};pthread_getname_np(pthread_self(),name,sizeof name);
  answer=!strncmp(name,"com.apple.coreanimation.display.",32) ||
         (kMacOS && (!strncmp(name,"ws_main_thread",14) || pthread_main_np()!=0));
 }
 return answer;
}
static uint64_t take() {return displayThread() && available()?call(0,0):0;}
static void end(std::atomic<uint64_t> &ticket) {if(const uint64_t t=ticket.exchange(0))call(t,0);}
static void abandon(std::atomic<uint64_t> &ticket) {if(const uint64_t t=ticket.exchange(0))call(t,1);}
static void noteSync() {
 gSync.fetch_add(1,std::memory_order_relaxed);
 if(available())call(0,2);
}
// The last commit that returned before its submission. The next one waits for it to be submitted: a frame's runtime work overlaps
// the next frame's CoreAnimation work, and no more (without it the display thread went on a frame each refresh while the encoding
// thread fell further behind).
static std::mutex &gDeferredLock=*new std::mutex;   // never destroyed (see gAskedLock)
static NBCommandBuffer *gDeferred;
}
// The GPU's IOSurface accesses, for the kernel (the board's DroidVMVirtioGpu3D.cpp, surfaceAccess): a command buffer that uses
// imported IOSurfaces names them as it commits (a ticket, each surface written or only read) and ends the ticket once it has
// completed, and the kernel's IOSurface lock waits for the tickets begun before it, as IOSurfaceLock waits for the GPU on Apple's.
// Without it WebKit's canvases, which CoreAnimation's Metal renderer draws and the CPU writes and reads in between, lost
// putImageData's pixels to the drawing still queued and read back half-drawn ones. A connection of its own, as the display hold's;
// a kernel without the op refuses the first ticket and the process asks no more.
namespace surfacesync {
static displayhold::CallFn gCall;
static unsigned gConnection,gSelector=256;
struct Record {uint32_t surface,written;};
enum {kRecordsPerCall=256};
// Begins a ticket (0), adds the records to one, or with none ends it; the ticket, 0 when refused. `ask` (the kernel's pad word):
// 1 waits for the writers of the ticket's read surfaces instead (awaitWriters), 2 asks whether the kernel does.
static uint64_t call(uint64_t ticket,const Record *records,uint32_t count,uint32_t ask=0) {
 struct {uint32_t magic,method;uint64_t ticket;uint32_t count,pad;Record records[kRecordsPerCall];} in;
 in.magic=0x4e544e4cu;in.method=0x7200+11;   // the tunnel's magic and the method (DROIDVM_VIRTGPU_METHOD + the surface op)
 in.ticket=ticket;in.count=count;in.pad=ask;
 if(count)memcpy(in.records,records,count*sizeof(Record));
 uint64_t out=0;size_t size=sizeof out;
 return gCall(gConnection,gSelector,&in,sizeof in-sizeof in.records+count*sizeof(Record),&out,&size)==0?out:0;
}
static bool available() { return false; }
// The IOSurfaces of `surfaces` (textures), each marked written when a texture of it is in `written`.
static uint64_t begin(NSSet *surfaces,NSSet *written) {
 if(!surfaces.count || !available())return 0;
 std::vector<Record> records;records.reserve(surfaces.count);
 for(NBTexture *texture in surfaces) {
  IOSurfaceRef surface=texture.surface;if(!surface)continue;
  const uint32_t id=IOSurfaceGetID(surface),write=[written containsObject:texture]?1:0;
  auto same=std::find_if(records.begin(),records.end(),[&](const Record &r){return r.surface==id;});
  if(same!=records.end())same->written|=write;else records.push_back({id,write});
 }
 uint64_t ticket=0;
 for(size_t at=0;at<records.size();at+=kRecordsPerCall) {
  const uint32_t count=(uint32_t)std::min<size_t>(kRecordsPerCall,records.size()-at);
  const uint64_t answer=call(ticket,records.data()+at,count);
  if(!ticket)ticket=answer;
  if(!ticket)break;
 }
 return ticket;
}
static void end(std::atomic<uint64_t> &ticket) {if(const uint64_t t=ticket.exchange(0))call(t,nullptr,0);}
// The render server's command buffers wait, before they are submitted, for the GPU work of other processes begun before them that
// writes a surface they read (the kernel's awaitWriters, at most 100 ms): the guest's GPU contexts run on the host's KGSL rings,
// which do not order one context's work after another's, and the render server's ring is ahead of the apps' (DRM2KGSL_PRIORITIES),
// so its composition could run before an app's drawing queued earlier, where Apple's GPU orders a read of an IOSurface after the
// writes queued before it. WebKit hands CoreAnimation a canvas's surface once its drawing is scheduled, not done. On the encoding
// thread, so the display thread goes on with the next frame. A kernel without the wait answers the question with a ticket of no
// surfaces, which this ends.
static bool awaits() {
 static const bool ok=[]{
  if(!isRenderServer() || !available())return false;
  const uint64_t answer=call(0,nullptr,0,2);
  if(answer==0x5265616457616974ull)return true;   // "ReadWait"
  if(answer)call(answer,nullptr,0);
  return false;
 }();
 return ok;
}
static void awaitWriters(const std::atomic<uint64_t> &ticket) {
 if(const uint64_t t=ticket.load())if(awaits())call(t,nullptr,0,1);
}
}
// Held while a resource wait reads an in-flight command buffer's runtime handle and while a locally refused command buffer frees it.
static std::mutex &gRuntimeHandleLock=*new std::mutex;   // never destroyed (see gAskedLock)
static void waitForResource(id resource) {
 encodeDrain();   // every committed command buffer's uses recorded
 const uint64_t began=nowUs();
 NSArray *pending;@synchronized(gInFlight){pending=gInFlight.allObjects;}
 for(NBCommandBuffer *commandBuffer in pending) {
  int dependency=-1;
  {
   std::lock_guard<std::mutex> guard(gRuntimeHandleLock);
   if([resource isKindOfClass:[NBBuffer class]])dependency=nmb_command_buffer_uses_buffer(commandBuffer.handle,[(NBBuffer *)resource handle]);
   else if([resource isKindOfClass:[NBTexture class]])dependency=nmb_command_buffer_uses_texture(commandBuffer.handle,[(NBTexture *)resource handle]);
  }
  gResourceChecks++;
  // An unknown result retains the old conservative wait. False means no matching storage
  // (or GPU work already completed), not a fabricated completion for a pending dependency.
  if(dependency!=0)[(id<MTLCommandBuffer>)commandBuffer waitUntilCompleted];else gResourceSkipped++;
 }
 gTimeResourceWait.add(began);
}
// /private/var/ngpu/debug/draw-stats (read when a process starts): for each draw, which kinds of an encoder's state changed since the draw
// before it in the encoder -- a setter that binds what is already bound changes nothing -- tallied per process into
// ngpu-draw-stats-<process>.txt in its temporary directory every 2000 draws (the render server's sandbox refuses /private/var/tmp): how
// often a draw binds what the draw before it bound, which a runtime that kept the last draw's bind work could skip.
// Which pipeline formats draw into which pass targets (telemetry DF rows): a pass key (colour 0 format, load action, a surface, a big target)
// with the bound pipeline's colour 0 format, counted at each pipeline bind. A state format that is not its target's is the case plain Metal
// stores with the target's byte order (BGRA8 exchanges bytes 0 and 2).
static std::mutex &gPassFormatLock=*new std::mutex;   // never destroyed (see gAskedLock)
static struct {uint64_t key,n;} gPassFormatRows[32];
static unsigned gPassFormatCount;
static void noteFormats(uint64_t key) {
 std::lock_guard<std::mutex> lock(gPassFormatLock);
 for(unsigned i=0;i<gPassFormatCount;i++)if(gPassFormatRows[i].key==key){gPassFormatRows[i].n++;return;}
 if(gPassFormatCount<32){gPassFormatRows[gPassFormatCount].key=key;gPassFormatRows[gPassFormatCount].n=1;gPassFormatCount++;}
}
static const bool gDrawStats=access("/private/var/ngpu/debug/draw-stats",F_OK)==0;
enum : uint32_t {kDSPipeline=1,kDSBuffer=2,kDSOffset=4,kDSBytes=8,kDSTexture=16,kDSSampler=32,kDSDepth=64,kDSViewport=128,kDSOther=256,kDSFirst=512};
struct DrawStateNote {std::unordered_map<uint32_t,std::pair<uintptr_t,uint64_t>> bound;uint32_t changed=kDSFirst;};
static std::atomic<uint64_t> gDSMasks[1024],gDSDraws,gDSRebinds;
static uint64_t hashBytes(const void *bytes,size_t length) {return bytes?hashSource((const uint8_t *)bytes,length)^length:0;}
static void writeDrawStats() {
 static std::mutex lock;std::lock_guard<std::mutex> guard(lock);
 std::vector<std::pair<uint64_t,uint32_t>> masks;
 for(uint32_t m=0;m<1024;m++)if(uint64_t n=gDSMasks[m].load())masks.push_back({n,m});
 std::sort(masks.rbegin(),masks.rend());
 NSString *path=[NSTemporaryDirectory() stringByAppendingPathComponent:[NSString stringWithFormat:@"ngpu-draw-stats-%s.txt",getprogname()]];
 FILE *f=fopen(path.fileSystemRepresentation,"w");if(!f)return;
 const uint64_t draws=gDSDraws.load();
 fprintf(f,"draws %llu, setters binding what was bound %llu\n",(unsigned long long)draws,(unsigned long long)gDSRebinds.load());
 static const char *const kinds[]={"pipeline","buffer","offset","bytes","texture","sampler","depth","viewport","other","first"};
 for(auto &[n,m]:masks) {
  std::string what;for(int k=0;k<10;k++)if(m&(1u<<k)){if(!what.empty())what+="+";what+=kinds[k];}
  fprintf(f,"%6.2f%% %llu %s\n",100.0*n/draws,(unsigned long long)n,what.empty()?"(nothing)":what.c_str());
 }
 fclose(f);
}
static uint64_t encodeCommandOf(id object) {
 if([object isKindOfClass:[NBCommandBuffer class]])return ((NBCommandBuffer *)object)->traceNumber;
 if([object isKindOfClass:[NBEncoder class]])return ((NBEncoder *)object).commandBuffer->traceNumber;
 return 0;
}
@implementation NBEncoder {
 std::unique_ptr<DrawStateNote> _drawNote;
}
- (void)dealloc {DetailSpan timing(16,(uintptr_t)_handle);if(_handle)nmb_encoder_discard(_handle);}
// A setter of `kind` at `key` (UINT32_MAX: one not compared) binding `object` with `value`, for the draw-stats tally.
- (void)noteState:(uint32_t)kind key:(uint32_t)key object:(const void *)object value:(uint64_t)value {
 if(!_drawNote)_drawNote.reset(new DrawStateNote);
 if(key!=UINT32_MAX) {
  auto &slot=_drawNote->bound[kind<<16|key];
  if(slot.first==(uintptr_t)object && slot.second==value){gDSRebinds++;return;}
  slot={(uintptr_t)object,value};
 }
 _drawNote->changed|=kind;
}
- (void)noteDraw {
 if(!_drawNote)_drawNote.reset(new DrawStateNote);
 gDSMasks[_drawNote->changed&1023]++;_drawNote->changed=0;
 if(++gDSDraws%2000==0)writeDrawStats();
}
- (bool)check:(bool)ok what:(const char *)what {
 if(!ok)[_commandBuffer refuse:[NSString stringWithFormat:@"%s: %@",what,lastError()]];
 return ok;
}
- (void)endEncoding {
 if(self.label.length)for(NSMutableDictionary *entry in _dumpEntries)entry[@"encoder"]=self.label;
 if(_dumpDraws)dumpLine(_commandBuffer,[NSString stringWithFormat:@"pass %u: %u draws %@",_commandBuffer.dumpPasses,_dumpDraws,self.label?:@""]);
 if(_dumpRuns.count>1 || _dumpDraws>6)for(NSArray *run in _dumpRuns)
  dumpLine(_commandBuffer,[NSString stringWithFormat:@"pass %u run: draws %@..%lu | %@ | depth %@",_commandBuffer.dumpPasses,run[2],
                           (unsigned long)([run[2] unsignedIntegerValue]+[run[3] unsignedIntegerValue]-1),run[0],run[1]]);
 ENCODE(NmbEncoder *handle=self->_handle;self->_handle=nullptr;
        if(!handle){[self->_commandBuffer refuse:@"endEncoding twice"];return;}
        if(![self check:nmb_encoder_end(handle) what:"endEncoding"])return;
        if(!self->_resolveCopies.empty()) {
         NmbEncoder *blit=nmb_blit_encoder_new(self->_commandBuffer.handle);
         if(!blit){[self check:false what:"single-sample resolve"];return;}
         for(const auto &c:self->_resolveCopies)
          [self check:nmb_blit_copy_texture(blit,c.source,c.sourceSlice,c.sourceLevel,c.sourceOrigin.data(),c.size.data(),
            c.destination,c.destinationSlice,c.destinationLevel,c.destinationOrigin.data()) what:"single-sample resolve"];
         [self check:nmb_encoder_end(blit) what:"single-sample resolve end"];
         self->_resolveCopies.clear();
        });
 encodeFlush();
}
- (void)insertDebugSignpost:(NSString *)s {(void)s;}
- (void)pushDebugGroup:(NSString *)s {(void)s;}
- (void)popDebugGroup {}
// NATIVE_METAL_DUMP_CB: what a stage has bound at an index, for the draws' lines.
- (void)dumpBind:(id)what index:(NSUInteger)index stage:(uint32_t)stage {
 if(!dumpMaybe(_commandBuffer))return;
 if(!_dumpBound)_dumpBound=[NSMutableDictionary dictionary];
 _dumpBound[@(stage<<8|(uint32_t)index)]=what?:[NSNull null];
}
// NATIVE_METAL_DUMP_CB: the first 6 draws of each pass, with the pipeline, the depth/stencil state and every bound buffer's first words.
// A caller builds a dump's text only under dumpMaybe(): without NATIVE_METAL_DUMP_CB the text was made and thrown away on every call
// (a setScissorRect: was a fifth of GFXBench's Driver Overhead 2 thread, and every drawPrimitives: formatted its line).
- (void)dumpDraw:(NSString *)what {
 if(!dumpMaybe(_commandBuffer))return;
 // Runs of draws with one pipeline and depth state, every draw counted: a pass's structure (geometry, then light volumes, ...).
 NSString *pipeline=[_dumpPipeline dumpInfo]?:@"no pipeline",*depth=_dumpDepth?[_dumpDepth dumpInfo]:@"none";
 NSMutableArray *last=_dumpRuns.lastObject;
 if(last && [last[0] isEqualToString:pipeline] && [last[1] isEqualToString:depth])last[3]=@([last[3] unsignedIntegerValue]+1);
 else if(_dumpRuns.count<200) {
  if(!_dumpRuns)_dumpRuns=[NSMutableArray array];
  [_dumpRuns addObject:[NSMutableArray arrayWithObjects:pipeline,depth,@(_dumpDraws+1),@1,nil]];
 }
 if(!dumpShown(++_dumpDraws) && !dumpMatched(pipeline))return;
 dumpLine(_commandBuffer,[NSString stringWithFormat:@"pass %u draw %u: %@ | %@ | depth %@",_commandBuffer.dumpPasses,_dumpDraws,what,
                          [_dumpPipeline dumpInfo]?:@"no pipeline",_dumpDepth?[_dumpDepth dumpInfo]:@"none"]);
 for(NSNumber *key in [_dumpBound.allKeys sortedArrayUsingSelector:@selector(compare:)]) {
  const uint32_t k=key.unsignedIntValue;id value=_dumpBound[key];
  // Key stage << 8 | index: stages 0-2 buffers and bytes, 4-6 textures, 8-10 samplers (compute, vertex, fragment).
  const uint32_t stage=(k>>8)&3,kind=(k>>8)>>2;
  NSString *where=[NSString stringWithFormat:@"  %s %s %u",stage==1?"vertex":stage==2?"fragment":"kernel",kind==1?"texture":kind==2?"sampler":"",
                   k&0xff];
  if(kind==1 && [value isKindOfClass:[NBTexture class]]) {
   NBTexture *t=value;const NmbTextureDescriptor d=t.descriptor;
   dumpLine(_commandBuffer,[NSString stringWithFormat:@"%@: %@ type %llu f%llu %llux%llux%llu array %llu mips %llu%@",where,dumpName(t),(unsigned long long)d.type,
                            (unsigned long long)d.format,(unsigned long long)d.width,(unsigned long long)d.height,(unsigned long long)d.depth,
                            (unsigned long long)d.array_length,(unsigned long long)d.levels,t.label.length?[@" " stringByAppendingString:t.label]:@""]);
  } else if(kind==2 && [value isKindOfClass:[NBSampler class]]) {
   const NmbSamplerDescriptor d=[(NBSampler *)value descriptor];
   dumpLine(_commandBuffer,[NSString stringWithFormat:@"%@: min %llu mag %llu mip %llu address %llu,%llu,%llu compare %llu lod %g..%g",where,
                            (unsigned long long)d.min_filter,(unsigned long long)d.mag_filter,(unsigned long long)d.mip_filter,
                            (unsigned long long)d.s_address,(unsigned long long)d.t_address,(unsigned long long)d.r_address,
                            (unsigned long long)d.compare,d.lod_min,d.lod_max]);
  } else if([value isKindOfClass:[NSData class]]) {
   NSData *data=value;
   dumpLine(_commandBuffer,[NSString stringWithFormat:@"%@ bytes %lu:%@",where,(unsigned long)data.length,dumpWords((const uint8_t *)data.bytes,data.length)]);
  } else if([value isKindOfClass:[NSArray class]]) {
   id<MTLBuffer> buffer=value[0];const NSUInteger offset=[value[1] unsignedIntegerValue];const uint8_t *contents=(const uint8_t *)buffer.contents;
   dumpLine(_commandBuffer,[NSString stringWithFormat:@"%@ buffer %lu+%lu%@:%@",where,(unsigned long)buffer.length,(unsigned long)offset,
                            buffer.label.length?[@" " stringByAppendingString:buffer.label]:@"",
                            contents && offset<buffer.length?dumpWords(contents+offset,buffer.length-offset):@" not CPU-visible"]);
  } else dumpLine(_commandBuffer,[where stringByAppendingString:@" nil"]);
 }
}
// Stage 0 compute, 1 vertex, 2 fragment (the bridge's numbering).
- (void)buffer:(id<MTLBuffer>)buffer offset:(NSUInteger)offset index:(NSUInteger)index stage:(uint32_t)stage {
 if(buffer && ![(id)buffer isKindOfClass:[NBBuffer class]]){[_commandBuffer refuse:@"foreign buffer"];return;}
 if(buffer)[_commandBuffer own:buffer];
 if(gDrawStats)[self noteState:kDSBuffer key:stage<<8|(uint32_t)index object:(__bridge const void *)buffer value:offset];
 if(dumpMaybe(_commandBuffer))[self dumpBind:buffer?@[buffer,@(offset)]:nil index:index stage:stage];
 ENCODE([self check:nmb_encoder_set_buffer(self->_handle,stage,buffer?[(NBBuffer *)buffer handle]:nullptr,offset,(uint32_t)index) what:"setBuffer"]);
}
- (void)texture:(id<MTLTexture>)texture index:(NSUInteger)index stage:(uint32_t)stage {
 if(texture && ![(id)texture isKindOfClass:[NBTexture class]]){[_commandBuffer refuse:@"foreign texture"];return;}
 refreshConvertedYCbCr(texture);
 if(gDrawStats)[self noteState:kDSTexture key:stage<<8|(uint32_t)index object:(__bridge const void *)texture value:0];
 static const bool captureInputs=getenv("NATIVE_METAL_DUMP_INPUTS")!=nullptr;
 const bool captureInput=stage==2 && captureInputs;
 if(texture && ((stage==0 && (texture.usage&MTLTextureUsageShaderWrite)) || captureInput) && dumpMaybe(_commandBuffer)) {
  if(!_dumpEntries)_dumpEntries=[NSMutableArray array];
  if(!_commandBuffer.dumpTargets)_commandBuffer.dumpTargets=[NSMutableArray array];
  const NSUInteger before=_commandBuffer.dumpTargets.count;
  dumpNote(_commandBuffer,_commandBuffer.dumpTargets,texture,0,0,
           captureInput?[NSString stringWithFormat:@"pass %u input texture %lu",_commandBuffer.dumpPasses,(unsigned long)index]:
                        [NSString stringWithFormat:@"kernel %u texture %lu",_commandBuffer.dumpKernels,(unsigned long)index]);
  if(_commandBuffer.dumpTargets.count>before)[_dumpEntries addObject:_commandBuffer.dumpTargets.lastObject];
 }
 if(texture){[_commandBuffer own:texture];}
 [self dumpBind:texture index:index stage:stage+4];
 if(texture && [(NBTexture *)texture surface]) {
  [_commandBuffer.surfaces addObject:texture];
  if(texture.usage&MTLTextureUsageShaderWrite)[_commandBuffer.writtenSurfaces addObject:texture];
 }
 if(texture && gWatchSources)[_commandBuffer watchTexture:(NBTexture *)texture];
 ENCODE([self check:nmb_encoder_set_texture(self->_handle,stage,texture?[(NBTexture *)texture handle]:nullptr,(uint32_t)index) what:"setTexture"]);
}
// useResource:usage:(stages:): a buffer or texture the encoder's later work reaches through an argument buffer (WebGPU's bind groups,
// an app's argument buffers), made resident by the runtime and kept alive with the command buffer as a bound one is.
- (void)use:(id<MTLResource>)resource usage:(MTLResourceUsage)usage stages:(uint64_t)stages {
 if(!resource)return;
 if([(id)resource isKindOfClass:[NBIndirectCommandBuffer class]]) {
  // Made resident for writing, its commands are the GPU's to write (WebGPU's render bundles clamp indexed draws into them so).
  [_commandBuffer own:resource];
  NmbIndirectCommandBuffer *icb=[(NBIndirectCommandBuffer *)resource handle];const uint64_t u=(uint64_t)usage;
  ENCODE([self check:nmb_encoder_use_icb(self->_handle,icb,u,stages) what:"useResource (indirect command buffer)"]);
  return;
 }
 NmbBuffer *buffer=nullptr;NmbTexture *texture=nullptr;
 if([(id)resource isKindOfClass:[NBBuffer class]])buffer=[(NBBuffer *)resource handle];
 else if([(id)resource isKindOfClass:[NBTexture class]]) {
  texture=[(NBTexture *)resource handle];
  if([(NBTexture *)resource surface]) {
   [_commandBuffer.surfaces addObject:resource];
   if(usage&MTLResourceUsageWrite)[_commandBuffer.writtenSurfaces addObject:resource];
  }
 } else {[_commandBuffer refuse:@"foreign resource in useResource"];return;}
 [_commandBuffer own:resource];
 const uint64_t u=(uint64_t)usage;
 ENCODE([self check:nmb_encoder_use_resource(self->_handle,buffer,texture,u,stages) what:"useResource"]);
}
// executeCommandsInBuffer:withRange: (range nil) or executeCommandsInBuffer:indirectBuffer:indirectBufferOffset: of a render or compute
// encoder: the commands' records run as they stand when the command buffer's work is submitted.
- (void)execute:(id<MTLIndirectCommandBuffer>)icb start:(NSUInteger)start count:(NSUInteger)count range:(id<MTLBuffer>)range offset:(NSUInteger)offset {
 if(![(id)icb isKindOfClass:[NBIndirectCommandBuffer class]]){[_commandBuffer refuse:@"foreign indirect command buffer"];return;}
 if(range && ![(id)range isKindOfClass:[NBBuffer class]]){[_commandBuffer refuse:@"foreign indirect range buffer"];return;}
 [_commandBuffer own:icb];
 if(range)[_commandBuffer own:range];
 NmbIndirectCommandBuffer *handle=[(NBIndirectCommandBuffer *)icb handle];NmbBuffer *rangeHandle=range?[(NBBuffer *)range handle]:nullptr;
 ENCODE([self check:nmb_encoder_execute_icb(self->_handle,handle,start,count,rangeHandle,offset) what:"executeCommandsInBuffer"]);
}
- (void)useHeap:(id<MTLHeap>)heap stagesRaw:(uint64_t)stages {
 if(!heap)return;
 NmbHeap *handle=heapHandle(heap);
 if(!handle){[_commandBuffer refuse:@"foreign heap in useHeap"];return;}
 [_commandBuffer own:heap];
 ENCODE([self check:nmb_encoder_use_heap(self->_handle,handle,stages) what:"useHeap"]);
}
- (void)sampler:(id<MTLSamplerState>)sampler index:(NSUInteger)index stage:(uint32_t)stage {
 if(sampler && ![(id)sampler isKindOfClass:[NBSampler class]]){[_commandBuffer refuse:@"foreign sampler"];return;}
 [self dumpBind:sampler index:index stage:stage+8];
 if(gDrawStats)[self noteState:kDSSampler key:stage<<8|(uint32_t)index object:(__bridge const void *)sampler value:0];
 ENCODE([self check:nmb_encoder_set_sampler(self->_handle,stage,sampler?[(NBSampler *)sampler handle]:nullptr,(uint32_t)index) what:"setSamplerState"]);
}
- (void)sampler:(id<MTLSamplerState>)sampler lodMin:(float)lodMin max:(float)lodMax index:(NSUInteger)index stage:(uint32_t)stage {
 if(sampler && ![(id)sampler isKindOfClass:[NBSampler class]]){[_commandBuffer refuse:@"foreign sampler"];return;}
 NBSampler *clamped=sampler?[(NBSampler *)sampler withLodMin:lodMin max:lodMax]:nil;
 if(sampler && !clamped){[_commandBuffer refuse:@"sampler with LOD clamps refused"];return;}
 [self sampler:(id<MTLSamplerState>)clamped index:index stage:stage];
}
- (void)bytes:(const void *)bytes length:(NSUInteger)length index:(NSUInteger)index stage:(uint32_t)stage {
 if(dumpMaybe(_commandBuffer))[self dumpBind:[NSData dataWithBytes:bytes length:length] index:index stage:stage];
 if(gDrawStats)[self noteState:kDSBytes key:stage<<8|(uint32_t)index object:nullptr value:hashBytes(bytes,length)];
 if(!encodeThreadOn()){[self check:nmb_encoder_set_bytes(_handle,stage,bytes,length,(uint32_t)index) what:"setBytes"];return;}
 std::vector<uint8_t> copy;
 if(bytes && length)copy.assign((const uint8_t *)bytes,(const uint8_t *)bytes+length);
 ENCODE_CALL([=,copy=std::move(copy)] {
  [self check:nmb_encoder_set_bytes(self->_handle,stage,copy.empty()?nullptr:copy.data(),length,(uint32_t)index) what:"setBytes"];
 });
}
- (void)fence:(id<MTLFence>)fence stages:(uint64_t)stages update:(bool)update {
 if(![(id)fence isKindOfClass:[NBFence class]]){[_commandBuffer refuse:@"foreign fence"];return;}
 ENCODE(NmbFence *handle=[(NBFence *)fence handle];
        [self check:update?nmb_encoder_update_fence(self->_handle,handle,stages):nmb_encoder_wait_fence(self->_handle,handle,stages)
               what:update?"updateFence":"waitForFence"]);
}
- (void)updateFence:(id<MTLFence>)fence {[self fence:fence stages:0 update:true];}
- (void)waitForFence:(id<MTLFence>)fence {[self fence:fence stages:0 update:false];}
- (void)offset:(NSUInteger)offset index:(NSUInteger)index stage:(uint32_t)stage {
 id bound=_dumpBound[@(stage<<8|(uint32_t)index)];
 if(gDrawStats)[self noteState:kDSOffset key:stage<<8|(uint32_t)index object:nullptr value:offset];
 if([bound isKindOfClass:[NSArray class]])[self dumpBind:@[bound[0],@(offset)] index:index stage:stage];
 ENCODE([self check:nmb_encoder_set_buffer_offset(self->_handle,stage,offset,(uint32_t)index) what:"setBufferOffset"]);
}
@end

@interface NBComputeEncoder : NBEncoder
@end
@implementation NBComputeEncoder
- (MTLDispatchType)dispatchType {return MTLDispatchTypeSerial;}
- (void)setComputePipelineState:(id<MTLComputePipelineState>)state {
 if(![(id)state isKindOfClass:[NBComputePipeline class]]){[self.commandBuffer refuse:@"foreign compute pipeline"];return;}
 ENCODE([self check:nmb_compute_set_pipeline(self.handle,[(NBComputePipeline *)state handle]) what:"setComputePipelineState"]);
}
- (void)setBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {[self buffer:b offset:o index:i stage:0];}
- (void)setBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i {[self offset:o index:i stage:0];}
- (void)setBuffers:(const id<MTLBuffer> __unsafe_unretained [])b offsets:(const NSUInteger [])o withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self buffer:b[k] offset:o[k] index:r.location+k stage:0];
}
- (void)setBytes:(const void *)p length:(NSUInteger)n atIndex:(NSUInteger)i {[self bytes:p length:n index:i stage:0];}
- (void)setTexture:(id<MTLTexture>)t atIndex:(NSUInteger)i {[self texture:t index:i stage:0];}
- (void)setTextures:(const id<MTLTexture> __unsafe_unretained [])t withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self texture:t[k] index:r.location+k stage:0];
}
- (void)setSamplerState:(id<MTLSamplerState>)s atIndex:(NSUInteger)i {[self sampler:s index:i stage:0];}
- (void)setSamplerState:(id<MTLSamplerState>)s lodMinClamp:(float)a lodMaxClamp:(float)b atIndex:(NSUInteger)i {[self sampler:s lodMin:a max:b index:i stage:0];}
- (void)setSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])s withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self sampler:s[k] index:r.location+k stage:0];
}
- (void)setSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])s lodMinClamps:(const float [])a lodMaxClamps:(const float [])b withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self sampler:s[k] lodMin:a[k] max:b[k] index:r.location+k stage:0];
}
- (void)setThreadgroupMemoryLength:(NSUInteger)n atIndex:(NSUInteger)i {
 ENCODE([self check:nmb_compute_set_threadgroup_memory(self.handle,(uint32_t)n,(uint32_t)i) what:"setThreadgroupMemoryLength"]);
}
- (void)dispatch:(MTLSize)size group:(MTLSize)group threads:(bool)threads {
 gDispatches++;self.commandBuffer->encodedWork.dispatches++;
 if(dumpMaybe(self.commandBuffer))
  [self dumpDraw:[NSString stringWithFormat:@"dispatch %lux%lux%lu %s %lux%lux%lu",(unsigned long)size.width,(unsigned long)size.height,
                  (unsigned long)size.depth,threads?"threads":"groups",(unsigned long)group.width,(unsigned long)group.height,(unsigned long)group.depth]];
 const std::array<uint64_t,3> s={size.width,size.height,size.depth},g={group.width,group.height,group.depth};
 ENCODE([self check:nmb_compute_dispatch(self.handle,s.data(),g.data(),threads) what:"dispatch"]);
}
- (void)dispatchThreads:(MTLSize)t threadsPerThreadgroup:(MTLSize)g {[self dispatch:t group:g threads:true];}
- (void)dispatchThreadgroups:(MTLSize)t threadsPerThreadgroup:(MTLSize)g {[self dispatch:t group:g threads:false];}
- (void)dispatchThreadgroupsWithIndirectBuffer:(id<MTLBuffer>)buffer indirectBufferOffset:(NSUInteger)offset threadsPerThreadgroup:(MTLSize)group {
 if(![(id)buffer isKindOfClass:[NBBuffer class]]){[self.commandBuffer refuse:@"foreign indirect buffer"];return;}
 [self.commandBuffer own:buffer];
 gDispatches++;self.commandBuffer->encodedWork.dispatches++;
 const std::array<uint64_t,3> g={group.width,group.height,group.depth};
 ENCODE([self check:nmb_compute_dispatch_indirect(self.handle,[(NBBuffer *)buffer handle],offset,g.data()) what:"indirect dispatch"]);
}
- (void)useResource:(id<MTLResource>)r usage:(MTLResourceUsage)u {[self use:r usage:u stages:0];}
- (void)useResources:(const id<MTLResource> __unsafe_unretained [])r count:(NSUInteger)n usage:(MTLResourceUsage)u {
 for(NSUInteger k=0;k<n;k++)[self use:r[k] usage:u stages:0];
}
- (void)useHeap:(id<MTLHeap>)h {[self useHeap:h stagesRaw:0];}
- (void)useHeaps:(const id<MTLHeap> __unsafe_unretained [])h count:(NSUInteger)n {for(NSUInteger k=0;k<n;k++)[self useHeap:h[k] stagesRaw:0];}
- (void)memoryBarrierWithScope:(MTLBarrierScope)s {(void)s;}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)icb withRange:(NSRange)r {[self execute:icb start:r.location count:r.length range:nil offset:0];}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)icb indirectBuffer:(id<MTLBuffer>)b indirectBufferOffset:(NSUInteger)o {
 [self execute:icb start:0 count:0 range:b offset:o];
}
@end

#include "RenderStateCache.h"
@interface NBRenderEncoder : NBEncoder {
 @public
 // The pass's target size, its current scissor (x0, y0, x1, y1; the whole target until set) and the bounding box of the scissors its
 // draws ran under (empty until a draw), for the SA row.
 uint32_t _targetW,_targetH,_scissor[4],_drawn[4];
 uint32_t _tileW,_tileH;   // the pass's tile size (tileWidth, tileHeight)
 RenderStateCache _stateCache;
 NBRenderPipeline *_cachedPipeline;
 NBDepthStencil *_cachedDepthStencil;
}
@property(nonatomic) uint64_t passKey;   // colour 0 format | load << 16 | surface << 18 | big << 19
@end
@implementation NBRenderEncoder
- (void)noteDrawArea {
 if(!_targetW)return;
 if(_drawn[2]<=_drawn[0] || _drawn[3]<=_drawn[1]){memcpy(_drawn,_scissor,sizeof _drawn);return;}
 _drawn[0]=std::min(_drawn[0],_scissor[0]);_drawn[1]=std::min(_drawn[1],_scissor[1]);
 _drawn[2]=std::max(_drawn[2],_scissor[2]);_drawn[3]=std::max(_drawn[3],_scissor[3]);
}
- (void)noteScissor:(const MTLScissorRect *)r count:(NSUInteger)count {
 if(!_targetW)return;
 uint32_t box[4]={UINT32_MAX,UINT32_MAX,0,0};
 for(NSUInteger i=0;i<count;i++) {
  const uint64_t x1=std::min<uint64_t>(r[i].x+r[i].width,_targetW),y1=std::min<uint64_t>(r[i].y+r[i].height,_targetH);
  box[0]=std::min<uint32_t>(box[0],(uint32_t)std::min<uint64_t>(r[i].x,_targetW));box[1]=std::min<uint32_t>(box[1],(uint32_t)std::min<uint64_t>(r[i].y,_targetH));
  box[2]=std::max<uint32_t>(box[2],(uint32_t)x1);box[3]=std::max<uint32_t>(box[3],(uint32_t)y1);
 }
 memcpy(_scissor,box,sizeof _scissor);
}
- (void)endEncoding {
 if(_targetW) {
  const uint64_t target=(uint64_t)_targetW*_targetH;
  const uint64_t drawn=_drawn[2]>_drawn[0] && _drawn[3]>_drawn[1]?(uint64_t)(_drawn[2]-_drawn[0])*(_drawn[3]-_drawn[1]):0;
  gBigPassesEnded++;gBigPassTargetPixels+=target;gBigPassScissorPixels+=drawn;
  if(!drawn)gBigPassesEmpty++;else if(drawn*10>=target*9)gBigPassesWhole++;
  EncodedWork &work=self.commandBuffer->encodedWork;
  work.big++;if(drawn*10>=target*9)work.whole++;
  _targetW=0;
 }
 _cachedPipeline=nil;
 _cachedDepthStencil=nil;
 [super endEncoding];
 if(dumpAtPassEnd() && dumpMaybe(self.commandBuffer))dumpPassSnapshot(self.commandBuffer,self.dumpEntries);
}
- (void)setRenderPipelineState:(id<MTLRenderPipelineState>)state {
 if(![(id)state isKindOfClass:[NBRenderPipeline class]]){[self.commandBuffer refuse:@"foreign render pipeline"];return;}
 if(dumpDescribes())self.dumpPipeline=state;
 if(gDrawStats)[self noteState:kDSPipeline key:0 object:(__bridge const void *)state value:0];
 if(!_stateCache.updatePipeline((__bridge const void *)state))return;
 _cachedPipeline=(NBRenderPipeline *)state;
 noteFormats(self.passKey|((uint64_t)((NBRenderPipeline *)state).stateFormat<<32));
 ENCODE([self check:nmb_render_set_pipeline(self.handle,[(NBRenderPipeline *)state handle]) what:"setRenderPipelineState"]);
}
- (void)setVertexBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {[self buffer:b offset:o index:i stage:1];}
- (void)setFragmentBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {[self buffer:b offset:o index:i stage:2];}
- (void)setVertexBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i {[self offset:o index:i stage:1];}
- (void)setFragmentBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i {[self offset:o index:i stage:2];}
- (void)setVertexBuffers:(const id<MTLBuffer> __unsafe_unretained [])b offsets:(const NSUInteger [])o withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self buffer:b[k] offset:o[k] index:r.location+k stage:1];
}
- (void)setFragmentBuffers:(const id<MTLBuffer> __unsafe_unretained [])b offsets:(const NSUInteger [])o withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self buffer:b[k] offset:o[k] index:r.location+k stage:2];
}
- (void)setVertexBytes:(const void *)p length:(NSUInteger)n atIndex:(NSUInteger)i {[self bytes:p length:n index:i stage:1];}
- (void)setFragmentBytes:(const void *)p length:(NSUInteger)n atIndex:(NSUInteger)i {[self bytes:p length:n index:i stage:2];}
- (void)setVertexTexture:(id<MTLTexture>)t atIndex:(NSUInteger)i {[self texture:t index:i stage:1];}
- (void)setFragmentTexture:(id<MTLTexture>)t atIndex:(NSUInteger)i {[self texture:t index:i stage:2];}
- (void)setFragmentTextures:(const id<MTLTexture> __unsafe_unretained [])t withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self texture:t[k] index:r.location+k stage:2];
}
- (void)setVertexSamplerState:(id<MTLSamplerState>)s atIndex:(NSUInteger)i {[self sampler:s index:i stage:1];}
- (void)setFragmentSamplerState:(id<MTLSamplerState>)s atIndex:(NSUInteger)i {[self sampler:s index:i stage:2];}
- (void)setVertexSamplerState:(id<MTLSamplerState>)s lodMinClamp:(float)a lodMaxClamp:(float)b atIndex:(NSUInteger)i {[self sampler:s lodMin:a max:b index:i stage:1];}
- (void)setFragmentSamplerState:(id<MTLSamplerState>)s lodMinClamp:(float)a lodMaxClamp:(float)b atIndex:(NSUInteger)i {[self sampler:s lodMin:a max:b index:i stage:2];}
- (void)setVertexSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])s withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self sampler:s[k] index:r.location+k stage:1];
}
- (void)setFragmentSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])s withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self sampler:s[k] index:r.location+k stage:2];
}
- (void)setVertexSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])s lodMinClamps:(const float [])a lodMaxClamps:(const float [])b withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self sampler:s[k] lodMin:a[k] max:b[k] index:r.location+k stage:1];
}
- (void)setFragmentSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])s lodMinClamps:(const float [])a lodMaxClamps:(const float [])b withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self sampler:s[k] lodMin:a[k] max:b[k] index:r.location+k stage:2];
}
- (void)setDepthStencilState:(id<MTLDepthStencilState>)state {
 if(state && ![(id)state isKindOfClass:[NBDepthStencil class]]){[self.commandBuffer refuse:@"foreign depth/stencil state"];return;}
 if(dumpDescribes())self.dumpDepth=state;
 if(gDrawStats)[self noteState:kDSDepth key:0 object:(__bridge const void *)state value:0];
 if(!_stateCache.updateDepthStencil((__bridge const void *)state))return;
 _cachedDepthStencil=(NBDepthStencil *)state;
 ENCODE([self check:nmb_render_set_depth_stencil(self.handle,state?[(NBDepthStencil *)state handle]:nullptr) what:"setDepthStencilState"]);
}
- (void)setViewport:(MTLViewport)v {
 const std::array<double,6> values={v.originX,v.originY,v.width,v.height,v.znear,v.zfar};
 if(dumpMaybe(self.commandBuffer) && dumpShown(self.dumpDraws+1))dumpLine(self.commandBuffer,[NSString stringWithFormat:@"pass %u viewport %g,%g %gx%g depth %g..%g",self.commandBuffer.dumpPasses,
                                                 v.originX,v.originY,v.width,v.height,v.znear,v.zfar]);
 if(gDrawStats)[self noteState:kDSViewport key:0 object:nullptr value:hashBytes(values.data(),sizeof values)];
 if(!_stateCache.updateViewport(values.data()))return;
 ENCODE([self check:nmb_render_set_viewport(self.handle,values.data()) what:"setViewport"]);
}
- (void)setViewports:(const MTLViewport *)v count:(NSUInteger)count {
 if(!v || !count || count>16){[self.commandBuffer refuse:@"invalid viewport array"];return;}
 if(count==1){[self setViewport:v[0]];return;}
 _stateCache.invalidateViewport();
 std::array<double,16*6> values{};
 for(NSUInteger i=0;i<count;i++) {
  double *dst=values.data()+i*6;
  dst[0]=v[i].originX;dst[1]=v[i].originY;dst[2]=v[i].width;dst[3]=v[i].height;dst[4]=v[i].znear;dst[5]=v[i].zfar;
 }
 ENCODE([self check:nmb_render_set_viewports(self.handle,values.data(),count) what:"setViewports"]);
}
- (void)setScissorRects:(const MTLScissorRect *)r count:(NSUInteger)count {
 if(!r || !count || count>16){[self.commandBuffer refuse:@"invalid scissor array"];return;}
 if(count==1){[self setScissorRect:r[0]];return;}
 _stateCache.invalidateScissor();
 [self noteScissor:r count:count];
 std::array<uint64_t,16*4> values{};
 for(NSUInteger i=0;i<count;i++) {
  uint64_t *dst=values.data()+i*4;
  dst[0]=r[i].x;dst[1]=r[i].y;dst[2]=r[i].width;dst[3]=r[i].height;
 }
 ENCODE([self check:nmb_render_set_scissors(self.handle,values.data(),count) what:"setScissorRects"]);
}
- (void)setScissorRect:(MTLScissorRect)r {
 const std::array<uint64_t,4> values={r.x,r.y,r.width,r.height};
 if(dumpMaybe(self.commandBuffer) && dumpShown(self.dumpDraws+1))dumpLine(self.commandBuffer,[NSString stringWithFormat:@"pass %u scissor %lu,%lu %lux%lu",self.commandBuffer.dumpPasses,
                                                 (unsigned long)r.x,(unsigned long)r.y,(unsigned long)r.width,(unsigned long)r.height]);
 if(gDrawStats)[self noteState:kDSViewport key:1 object:nullptr value:hashBytes(values.data(),sizeof values)];
 if(!_stateCache.updateScissor(values.data()))return;
 [self noteScissor:&r count:1];
 ENCODE([self check:nmb_render_set_scissor(self.handle,values.data()) what:"setScissorRect"]);
}
// The runtime takes cull mode, winding and fill mode together; RenderStateCache starts at Metal's defaults.
- (void)rasterCull:(uint64_t)cull winding:(uint64_t)winding fill:(uint64_t)fill {
 if(dumpMaybe(self.commandBuffer) && dumpShown(self.dumpDraws+1))dumpLine(self.commandBuffer,[NSString stringWithFormat:@"pass %u cull %llu winding %llu fill %llu",self.commandBuffer.dumpPasses,
                                                 cull,winding,fill]);
 if(gDrawStats)[self noteState:kDSOther key:UINT32_MAX object:nullptr value:0];
 ENCODE([self check:nmb_render_set_raster(self.handle,cull,winding,fill) what:"raster state"]);
}
- (void)setCullMode:(MTLCullMode)m {
 const uint64_t v=(uint64_t)m;
 if(!_stateCache.updateCullMode(v) && !gDrawStats && !dumpMaybe(self.commandBuffer))return;
 [self rasterCull:v winding:_stateCache.frontFacingWinding fill:_stateCache.triangleFillMode];
}
- (void)setFrontFacingWinding:(MTLWinding)w {
 const uint64_t v=(uint64_t)w;
 if(!_stateCache.updateWinding(v) && !gDrawStats && !dumpMaybe(self.commandBuffer))return;
 [self rasterCull:_stateCache.cullMode winding:v fill:_stateCache.triangleFillMode];
}
- (void)setTriangleFillMode:(MTLTriangleFillMode)f {
 const uint64_t v=(uint64_t)f;
 if(!_stateCache.updateFillMode(v) && !gDrawStats && !dumpMaybe(self.commandBuffer))return;
 [self rasterCull:_stateCache.cullMode winding:_stateCache.frontFacingWinding fill:v];
}
- (void)setDepthBias:(float)bias slopeScale:(float)slope clamp:(float)clamp {
 if(gDrawStats)[self noteState:kDSOther key:UINT32_MAX object:nullptr value:0];
 if(!_stateCache.updateDepthBias(bias,slope,clamp))return;
 ENCODE([self check:nmb_render_set_depth_bias(self.handle,bias,slope,clamp) what:"setDepthBias"]);
}
- (void)setLineWidth:(float)width {ENCODE([self check:nmb_render_set_line_width(self.handle,width) what:"setLineWidth"]);}
- (void)setDepthClipMode:(MTLDepthClipMode)mode {
 static std::atomic<bool> told{false};
 if(mode!=MTLDepthClipModeClip && !told.exchange(true))NBLOG(@"native-metal: depth clamp requested; drawn with depth clipping");
}
- (void)setVisibilityResultMode:(MTLVisibilityResultMode)mode offset:(NSUInteger)offset {
 ENCODE([self check:nmb_render_set_visibility_mode(self.handle,mode,offset) what:"setVisibilityResultMode"]);
}
- (void)setFragmentTexture:(id<MTLTexture>)t atTextureIndex:(NSUInteger)ti samplerState:(id<MTLSamplerState>)s atSamplerIndex:(NSUInteger)si {
 [self texture:t index:ti stage:2];[self sampler:s index:si stage:2];
}
// Tile shaders (a render pipeline state made from a tile descriptor, dispatched per tile of the pass) go to the runtime, which runs the
// tile function as a compute dispatch between two instances of the pass. The tile stage is stage 3 of the binders.
// The tile size is the pass descriptor's, or Metal's default for the pass's samples (32, and 16 at 4 samples); it is answered here
// because the runtime's encoder is made later, on the encoding thread.
- (NSUInteger)tileWidth {return _tileW;}
- (NSUInteger)tileHeight {return _tileH;}
- (void)setTileBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o atIndex:(NSUInteger)i {[self buffer:b offset:o index:i stage:3];}
- (void)setTileBufferOffset:(NSUInteger)o atIndex:(NSUInteger)i {[self offset:o index:i stage:3];}
- (void)setTileBuffers:(const id<MTLBuffer> __unsafe_unretained [])b offsets:(const NSUInteger [])o withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self buffer:b[k] offset:o[k] index:r.location+k stage:3];
}
- (void)setTileBytes:(const void *)p length:(NSUInteger)n atIndex:(NSUInteger)i {[self bytes:p length:n index:i stage:3];}
- (void)setTileTexture:(id<MTLTexture>)t atIndex:(NSUInteger)i {[self texture:t index:i stage:3];}
- (void)setTileTextures:(const id<MTLTexture> __unsafe_unretained [])t withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self texture:t[k] index:r.location+k stage:3];
}
- (void)setTileSamplerState:(id<MTLSamplerState>)s atIndex:(NSUInteger)i {[self sampler:s index:i stage:3];}
- (void)setTileSamplerState:(id<MTLSamplerState>)s lodMinClamp:(float)a lodMaxClamp:(float)b atIndex:(NSUInteger)i {[self sampler:s lodMin:a max:b index:i stage:3];}
- (void)setTileSamplerStates:(const id<MTLSamplerState> __unsafe_unretained [])s withRange:(NSRange)r {
 for(NSUInteger k=0;k<r.length;k++)[self sampler:s[k] index:r.location+k stage:3];
}
- (void)setThreadgroupMemoryLength:(NSUInteger)length offset:(NSUInteger)offset atIndex:(NSUInteger)index {
 ENCODE([self check:nmb_render_set_threadgroup_memory_length(self.handle,length,offset,(uint32_t)index) what:"setThreadgroupMemoryLength"]);
}
- (void)dispatchThreadsPerTile:(MTLSize)size {
 const uint64_t threads[3]={size.width,size.height,size.depth};gTileDispatches++;
 ENCODE([self check:nmb_render_dispatch_threads_per_tile(self.handle,threads) what:"dispatchThreadsPerTile"]);
}
- (void)dispatchThreadsPerTile:(MTLSize)size inRegion:(MTLRegion)region {
 const uint64_t threads[3]={size.width,size.height,size.depth};
 const uint64_t words[6]={region.origin.x,region.origin.y,region.origin.z,region.size.width,region.size.height,region.size.depth};gTileDispatches++;
 ENCODE([self check:nmb_render_dispatch_threads_per_tile_in_region(self.handle,threads,words) what:"dispatchThreadsPerTile"]);
}
- (void)setStencilReferenceValue:(uint32_t)v {
 if(gDrawStats)[self noteState:kDSOther key:UINT32_MAX object:nullptr value:0];
 if(!_stateCache.updateStencilReference(v,v))return;
 ENCODE([self check:nmb_render_set_stencil_reference(self.handle,v,v) what:"setStencilReferenceValue"]);
}
- (void)setStencilFrontReferenceValue:(uint32_t)f backReferenceValue:(uint32_t)b {
 if(gDrawStats)[self noteState:kDSOther key:UINT32_MAX object:nullptr value:0];
 if(!_stateCache.updateStencilReference(f,b))return;
 ENCODE([self check:nmb_render_set_stencil_reference(self.handle,f,b) what:"setStencilReferenceValues"]);
}
- (void)setBlendColorRed:(float)r green:(float)g blue:(float)b alpha:(float)a {
 const std::array<float,4> c={r,g,b,a};
 if(gDrawStats)[self noteState:kDSOther key:UINT32_MAX object:nullptr value:0];
 if(!_stateCache.updateBlendColor(c.data()))return;
 ENCODE([self check:nmb_render_set_blend_color(self.handle,c.data()) what:"setBlendColor"]);
}
// NATIVE_METAL_SKIP_DRAWS=PASS:FIRST:LAST: every command buffer's render pass PASS (counted from 1) leaves out its draws FIRST..LAST
// (counted from 1), to find which draws make what a frame shows.
- (BOOL)skipDraw {
 struct Skip {unsigned pass,first,last;};
 static const Skip skip=[]{
  Skip s={};const char *v=getenv("NATIVE_METAL_SKIP_DRAWS");
  if(v && sscanf(v,"%u:%u:%u",&s.pass,&s.first,&s.last)!=3)s.pass=0;
  return s;
 }();
 const uint32_t index=++self.drawIndex;
 return skip.pass && self.commandBuffer.dumpPasses==skip.pass && index>=skip.first && index<=skip.last;
}
- (void)drawPrimitives:(MTLPrimitiveType)t vertexStart:(NSUInteger)s vertexCount:(NSUInteger)n instanceCount:(NSUInteger)i baseInstance:(NSUInteger)b {
 if([self skipDraw])return;
 gDraws++;self.commandBuffer->encodedWork.draws++;if(gDrawStats)[self noteDraw];[self noteDrawArea];
 if(dumpMaybe(self.commandBuffer))[self dumpDraw:[NSString stringWithFormat:@"prim %lu start %lu count %lu instances %lu base %lu",(unsigned long)t,(unsigned long)s,(unsigned long)n,
                 (unsigned long)i,(unsigned long)b]];
 ENCODE([self check:nmb_render_draw(self.handle,t,(uint32_t)s,(uint32_t)n,(uint32_t)i,(uint32_t)b) what:"drawPrimitives"]);
}
- (void)drawPrimitives:(MTLPrimitiveType)t vertexStart:(NSUInteger)s vertexCount:(NSUInteger)n instanceCount:(NSUInteger)i {
 [self drawPrimitives:t vertexStart:s vertexCount:n instanceCount:i baseInstance:0];
}
- (void)drawPrimitives:(MTLPrimitiveType)t vertexStart:(NSUInteger)s vertexCount:(NSUInteger)n {
 [self drawPrimitives:t vertexStart:s vertexCount:n instanceCount:1 baseInstance:0];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)t indexCount:(NSUInteger)n indexType:(MTLIndexType)k indexBuffer:(id<MTLBuffer>)b indexBufferOffset:(NSUInteger)o
                instanceCount:(NSUInteger)i baseVertex:(NSInteger)v baseInstance:(NSUInteger)bi {
 if(![(id)b isKindOfClass:[NBBuffer class]]){[self.commandBuffer refuse:@"foreign index buffer"];return;}
 [self.commandBuffer own:b];
 if([self skipDraw])return;
 gDraws++;self.commandBuffer->encodedWork.draws++;if(gDrawStats)[self noteDraw];[self noteDrawArea];
 if(dumpMaybe(self.commandBuffer) && dumpShown(self.dumpDraws+1)) {
  const uint8_t *indices=(const uint8_t *)b.contents;const unsigned size=k==MTLIndexTypeUInt16?2:4;
  NSMutableString *first=[NSMutableString string];
  for(NSUInteger j=0;indices && j<4 && o+(j+1)*size<=b.length;j++) {
   uint32_t index=0;memcpy(&index,indices+o+j*size,size);[first appendFormat:@" %u",index];
  }
  [self dumpDraw:[NSString stringWithFormat:@"indexed prim %lu count %lu type %lu offset %lu of %lu (first%@) instances %lu baseVertex %ld base %lu",
                  (unsigned long)t,(unsigned long)n,(unsigned long)k,(unsigned long)o,(unsigned long)b.length,first.length?first:@" unseen",
                  (unsigned long)i,(long)v,(unsigned long)bi]];
 } else [self dumpDraw:@"indexed"];
 ENCODE([self check:nmb_render_draw_indexed(self.handle,t,(uint32_t)n,k,[(NBBuffer *)b handle],o,(uint32_t)i,(int32_t)v,(uint32_t)bi) what:"drawIndexedPrimitives"]);
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)t indexCount:(NSUInteger)n indexType:(MTLIndexType)k indexBuffer:(id<MTLBuffer>)b indexBufferOffset:(NSUInteger)o
                instanceCount:(NSUInteger)i {
 [self drawIndexedPrimitives:t indexCount:n indexType:k indexBuffer:b indexBufferOffset:o instanceCount:i baseVertex:0 baseInstance:0];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)t indexCount:(NSUInteger)n indexType:(MTLIndexType)k indexBuffer:(id<MTLBuffer>)b indexBufferOffset:(NSUInteger)o {
 [self drawIndexedPrimitives:t indexCount:n indexType:k indexBuffer:b indexBufferOffset:o instanceCount:1 baseVertex:0 baseInstance:0];
}
// WebGPU's drawIndirect and drawIndexedIndirect (the arguments are read on the GPU, so the draw dump shows none).
- (void)indirectDraw:(MTLPrimitiveType)t indexType:(MTLIndexType)k indexBuffer:(id<MTLBuffer>)b indexBufferOffset:(NSUInteger)o
      indirectBuffer:(id<MTLBuffer>)ib indirectBufferOffset:(NSUInteger)io {
 if(b && ![(id)b isKindOfClass:[NBBuffer class]]){[self.commandBuffer refuse:@"foreign index buffer"];return;}
 if(![(id)ib isKindOfClass:[NBBuffer class]]){[self.commandBuffer refuse:@"foreign indirect buffer"];return;}
 if(b)[self.commandBuffer own:b];
 [self.commandBuffer own:ib];
 if([self skipDraw])return;
 gDraws++;self.commandBuffer->encodedWork.draws++;if(gDrawStats)[self noteDraw];
 [self dumpDraw:b?@"indexed indirect":@"indirect"];
 NmbBuffer *indices=b?[(NBBuffer *)b handle]:nullptr,*indirect=[(NBBuffer *)ib handle];
 ENCODE([self check:nmb_render_draw_indirect(self.handle,t,k,indices,o,indirect,io) what:"indirect draw"]);
}
- (void)drawPrimitives:(MTLPrimitiveType)t indirectBuffer:(id<MTLBuffer>)ib indirectBufferOffset:(NSUInteger)io {
 [self indirectDraw:t indexType:MTLIndexTypeUInt32 indexBuffer:nil indexBufferOffset:0 indirectBuffer:ib indirectBufferOffset:io];
}
- (void)drawIndexedPrimitives:(MTLPrimitiveType)t indexType:(MTLIndexType)k indexBuffer:(id<MTLBuffer>)b indexBufferOffset:(NSUInteger)o
               indirectBuffer:(id<MTLBuffer>)ib indirectBufferOffset:(NSUInteger)io {
 if(!b){[self.commandBuffer refuse:@"indexed indirect draw without an index buffer"];return;}
 [self indirectDraw:t indexType:k indexBuffer:b indexBufferOffset:o indirectBuffer:ib indirectBufferOffset:io];
}
// ---- tessellation ----
// A buffer a patch draw reads, kept alive with the command buffer; NO (refused) for one this frontend did not make.
- (BOOL)own:(id<MTLBuffer>)b what:(NSString *)what {
 if(!b)return YES;
 if(![(id)b isKindOfClass:[NBBuffer class]]){[self.commandBuffer refuse:[@"foreign " stringByAppendingString:what]];return NO;}
 [self.commandBuffer own:b];return YES;
}
- (void)setTessellationFactorBuffer:(id<MTLBuffer>)b offset:(NSUInteger)o instanceStride:(NSUInteger)stride {
 if(![self own:b what:@"tessellation factor buffer"])return;
 ENCODE([self check:nmb_render_set_tessellation_factor_buffer(self.handle,b?[(NBBuffer *)b handle]:nullptr,o,stride) what:"setTessellationFactorBuffer"]);
}
- (void)setTessellationFactorScale:(float)scale {
 ENCODE([self check:nmb_render_set_tessellation_factor_scale(self.handle,scale) what:"setTessellationFactorScale"]);
}
- (void)patches:(NSUInteger)points start:(NSUInteger)start count:(NSUInteger)count patchIndex:(id<MTLBuffer>)pi offset:(NSUInteger)po
          points:(id<MTLBuffer>)ci offset:(NSUInteger)co instances:(NSUInteger)instances base:(NSUInteger)base indirect:(id<MTLBuffer>)ib offset:(NSUInteger)io {
 if(![self own:pi what:@"patch index buffer"] || ![self own:ci what:@"control point index buffer"] || ![self own:ib what:@"indirect buffer"])return;
 if([self skipDraw])return;
 gDraws++;self.commandBuffer->encodedWork.draws++;if(gDrawStats)[self noteDraw];[self noteDrawArea];
 if(dumpMaybe(self.commandBuffer))[self dumpDraw:[NSString stringWithFormat:@"patches %lu start %lu count %lu instances %lu base %lu%@",(unsigned long)points,(unsigned long)start,
                 (unsigned long)count,(unsigned long)instances,(unsigned long)base,ib?@" indirect":@""]];
 ENCODE([self check:nmb_render_draw_patches(self.handle,(uint32_t)points,(uint32_t)start,(uint32_t)count,pi?[(NBBuffer *)pi handle]:nullptr,po,
     ci?[(NBBuffer *)ci handle]:nullptr,co,(uint32_t)instances,(uint32_t)base,ib?[(NBBuffer *)ib handle]:nullptr,io) what:"drawPatches"]);
}
- (void)drawPatches:(NSUInteger)n patchStart:(NSUInteger)s patchCount:(NSUInteger)c patchIndexBuffer:(id<MTLBuffer>)pi patchIndexBufferOffset:(NSUInteger)po
      instanceCount:(NSUInteger)i baseInstance:(NSUInteger)b {
 [self patches:n start:s count:c patchIndex:pi offset:po points:nil offset:0 instances:i base:b indirect:nil offset:0];
}
- (void)drawPatches:(NSUInteger)n patchIndexBuffer:(id<MTLBuffer>)pi patchIndexBufferOffset:(NSUInteger)po indirectBuffer:(id<MTLBuffer>)ib
 indirectBufferOffset:(NSUInteger)io {
 if(!ib){[self.commandBuffer refuse:@"nil indirect buffer"];return;}
 [self patches:n start:0 count:0 patchIndex:pi offset:po points:nil offset:0 instances:0 base:0 indirect:ib offset:io];
}
- (void)drawIndexedPatches:(NSUInteger)n patchStart:(NSUInteger)s patchCount:(NSUInteger)c patchIndexBuffer:(id<MTLBuffer>)pi
    patchIndexBufferOffset:(NSUInteger)po controlPointIndexBuffer:(id<MTLBuffer>)ci controlPointIndexBufferOffset:(NSUInteger)co
             instanceCount:(NSUInteger)i baseInstance:(NSUInteger)b {
 if(!ci){[self.commandBuffer refuse:@"nil control point index buffer"];return;}
 [self patches:n start:s count:c patchIndex:pi offset:po points:ci offset:co instances:i base:b indirect:nil offset:0];
}
- (void)drawIndexedPatches:(NSUInteger)n patchIndexBuffer:(id<MTLBuffer>)pi patchIndexBufferOffset:(NSUInteger)po
   controlPointIndexBuffer:(id<MTLBuffer>)ci controlPointIndexBufferOffset:(NSUInteger)co indirectBuffer:(id<MTLBuffer>)ib
      indirectBufferOffset:(NSUInteger)io {
 if(!ci || !ib){[self.commandBuffer refuse:@"nil control point index or indirect buffer"];return;}
 [self patches:n start:0 count:0 patchIndex:pi offset:po points:ci offset:co instances:0 base:0 indirect:ib offset:io];
}
- (void)useResource:(id<MTLResource>)r usage:(MTLResourceUsage)u stages:(MTLRenderStages)s {[self use:r usage:u stages:(uint64_t)s];}
- (void)useResources:(const id<MTLResource> __unsafe_unretained [])r count:(NSUInteger)n usage:(MTLResourceUsage)u stages:(MTLRenderStages)s {
 for(NSUInteger k=0;k<n;k++)[self use:r[k] usage:u stages:(uint64_t)s];
}
// The forms without stages (deprecated in Metal) reach both the vertex and fragment stages.
- (void)useResource:(id<MTLResource>)r usage:(MTLResourceUsage)u {[self use:r usage:u stages:MTLRenderStageVertex|MTLRenderStageFragment];}
- (void)useResources:(const id<MTLResource> __unsafe_unretained [])r count:(NSUInteger)n usage:(MTLResourceUsage)u {
 for(NSUInteger k=0;k<n;k++)[self use:r[k] usage:u stages:MTLRenderStageVertex|MTLRenderStageFragment];
}
- (void)useHeap:(id<MTLHeap>)h stages:(MTLRenderStages)s {[self useHeap:h stagesRaw:(uint64_t)s];}
- (void)useHeaps:(const id<MTLHeap> __unsafe_unretained [])h count:(NSUInteger)n stages:(MTLRenderStages)s {
 for(NSUInteger k=0;k<n;k++)[self useHeap:h[k] stagesRaw:(uint64_t)s];
}
- (void)useHeap:(id<MTLHeap>)h {[self useHeap:h stagesRaw:MTLRenderStageVertex|MTLRenderStageFragment];}
- (void)useHeaps:(const id<MTLHeap> __unsafe_unretained [])h count:(NSUInteger)n {
 for(NSUInteger k=0;k<n;k++)[self useHeap:h[k] stagesRaw:MTLRenderStageVertex|MTLRenderStageFragment];
}
- (void)updateFence:(id<MTLFence>)fence afterStages:(MTLRenderStages)stages {[self fence:fence stages:stages update:true];}
- (void)waitForFence:(id<MTLFence>)fence beforeStages:(MTLRenderStages)stages {[self fence:fence stages:stages update:false];}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)icb withRange:(NSRange)r {
 gDraws++;self.commandBuffer->encodedWork.draws++;
 [self execute:icb start:r.location count:r.length range:nil offset:0];
}
- (void)executeCommandsInBuffer:(id<MTLIndirectCommandBuffer>)icb indirectBuffer:(id<MTLBuffer>)b indirectBufferOffset:(NSUInteger)o {
 gDraws++;self.commandBuffer->encodedWork.draws++;
 [self execute:icb start:0 count:0 range:b offset:o];
}
// WebGPU orders a draw's reads after the writes of the draws before it so (its indirect draws' clamped arguments, the indexed draws its
// render bundles clamp into their indirect command buffers).
- (void)memoryBarrierWithScope:(MTLBarrierScope)s afterStages:(MTLRenderStages)a beforeStages:(MTLRenderStages)b {
 ENCODE([self check:nmb_render_memory_barrier(self.handle,s,a,b) what:"memoryBarrierWithScope:afterStages:beforeStages:"]);
}
// The SDK's replacement for textureBarrier.
- (void)textureBarrier {
 [self memoryBarrierWithScope:MTLBarrierScopeRenderTargets afterStages:MTLRenderStageFragment beforeStages:MTLRenderStageFragment];
}
@end

@interface NBBlitEncoder : NBEncoder
@end
@implementation NBBlitEncoder
// The arguments are passed as a plain array: an NSArray literal raises on a nil element, and a nil resource (a refused allocation) must fail the
// command buffer like any invalid argument, not abort the host process.
#define NB_OBJECTS(...) ((__unsafe_unretained id[]){__VA_ARGS__})
- (bool)buffers:(__unsafe_unretained id *)objects count:(size_t)count {
 for(size_t i=0;i<count;i++)if(![objects[i] isKindOfClass:[NBBuffer class]]){[self.commandBuffer refuse:@"missing or foreign blit buffer"];return false;}
 for(size_t i=0;i<count;i++)[self.commandBuffer own:objects[i]];
 return true;
}
- (bool)textures:(__unsafe_unretained id *)objects count:(size_t)count {
 for(size_t i=0;i<count;i++) {
  id o=objects[i];
  if(![o isKindOfClass:[NBTexture class]]){[self.commandBuffer refuse:@"missing or foreign blit texture"];return false;}
  [self.commandBuffer own:o];
  if([(NBTexture *)o surface]){[self.commandBuffer.surfaces addObject:o];[self.commandBuffer.writtenSurfaces addObject:o];}
 }
 return true;
}
- (void)copyFromBuffer:(id<MTLBuffer>)s sourceOffset:(NSUInteger)so toBuffer:(id<MTLBuffer>)d destinationOffset:(NSUInteger)dO size:(NSUInteger)n {
 if(![self buffers:NB_OBJECTS(s,d) count:2])return;
 ENCODE([self check:nmb_blit_copy_buffer(self.handle,[(NBBuffer *)s handle],so,[(NBBuffer *)d handle],dO,n) what:"copyFromBuffer:toBuffer:"]);
}
- (void)fillBuffer:(id<MTLBuffer>)b range:(NSRange)r value:(uint8_t)v {
 if(![self buffers:NB_OBJECTS(b) count:1])return;
 ENCODE([self check:nmb_blit_fill_buffer(self.handle,[(NBBuffer *)b handle],r.location,r.location+r.length,v) what:"fillBuffer"]);
}
// Indirect command buffers' commands, copied, reset and optimized as the command buffer runs (WebGPU trims a render bundle's so).
- (bool)icbs:(__unsafe_unretained id *)objects count:(size_t)count {
 for(size_t i=0;i<count;i++)if(![objects[i] isKindOfClass:[NBIndirectCommandBuffer class]]){[self.commandBuffer refuse:@"missing or foreign indirect command buffer"];return false;}
 for(size_t i=0;i<count;i++)[self.commandBuffer own:objects[i]];
 return true;
}
- (void)copyIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)s sourceRange:(NSRange)r destination:(id<MTLIndirectCommandBuffer>)d destinationIndex:(NSUInteger)i {
 if(![self icbs:NB_OBJECTS(s,d) count:2])return;
 ENCODE([self check:nmb_blit_copy_icb(self.handle,[(NBIndirectCommandBuffer *)s handle],r.location,r.length,[(NBIndirectCommandBuffer *)d handle],i)
         what:"copyIndirectCommandBuffer"]);
}
- (void)resetCommandsInBuffer:(id<MTLIndirectCommandBuffer>)b withRange:(NSRange)r {
 if(![self icbs:NB_OBJECTS(b) count:1])return;
 ENCODE([self check:nmb_blit_reset_icb(self.handle,[(NBIndirectCommandBuffer *)b handle],r.location,r.length,false) what:"resetCommandsInBuffer"]);
}
- (void)optimizeIndirectCommandBuffer:(id<MTLIndirectCommandBuffer>)b withRange:(NSRange)r {
 if(![self icbs:NB_OBJECTS(b) count:1])return;
 ENCODE([self check:nmb_blit_reset_icb(self.handle,[(NBIndirectCommandBuffer *)b handle],r.location,r.length,true) what:"optimizeIndirectCommandBuffer"]);
}
- (void)copyFromTexture:(id<MTLTexture>)s sourceSlice:(NSUInteger)ss sourceLevel:(NSUInteger)sl sourceOrigin:(MTLOrigin)so sourceSize:(MTLSize)z
              toTexture:(id<MTLTexture>)d destinationSlice:(NSUInteger)ds destinationLevel:(NSUInteger)dl destinationOrigin:(MTLOrigin)dO {
 if(![self textures:NB_OBJECTS(s,d) count:2])return;
 if(dumpMaybe(self.commandBuffer))
  dumpLine(self.commandBuffer,[NSString stringWithFormat:@"blit copy %@ slice %lu level %lu %lu,%lu %lux%lu -> %@ slice %lu level %lu %lu,%lu",dumpName(s),
           (unsigned long)ss,(unsigned long)sl,(unsigned long)so.x,(unsigned long)so.y,(unsigned long)z.width,(unsigned long)z.height,dumpName(d),
           (unsigned long)ds,(unsigned long)dl,(unsigned long)dO.x,(unsigned long)dO.y]);
 const std::array<uint64_t,3> a={so.x,so.y,so.z},size={z.width,z.height,z.depth},b={dO.x,dO.y,dO.z};
 ENCODE([self check:nmb_blit_copy_texture(self.handle,[(NBTexture *)s handle],ss,sl,a.data(),size.data(),[(NBTexture *)d handle],ds,dl,b.data())
                what:"copyFromTexture:toTexture:"]);
}
- (void)copyFromTexture:(id<MTLTexture>)s sourceSlice:(NSUInteger)ss sourceLevel:(NSUInteger)sl toTexture:(id<MTLTexture>)d
 destinationSlice:(NSUInteger)ds destinationLevel:(NSUInteger)dl sliceCount:(NSUInteger)ns levelCount:(NSUInteger)nl {
 if(![self textures:NB_OBJECTS(s,d) count:2])return;
 auto slices=[](id<MTLTexture> t)->NSUInteger {return t.arrayLength*((t.textureType==MTLTextureTypeCube || t.textureType==MTLTextureTypeCubeArray)?6:1);};
 if(sl>s.mipmapLevelCount || nl>s.mipmapLevelCount-sl || dl>d.mipmapLevelCount || nl>d.mipmapLevelCount-dl ||
    ss>slices(s) || ns>slices(s)-ss || ds>slices(d) || ns>slices(d)-ds) {[self.commandBuffer refuse:@"texture copy range out of bounds"];return;}
 for(NSUInteger slice=0;slice<ns;slice++)for(NSUInteger level=0;level<nl;level++) {
  const NSUInteger mip=sl+level;
  MTLSize size=MTLSizeMake(MAX(s.width>>mip,(NSUInteger)1),MAX(s.height>>mip,(NSUInteger)1),MAX(s.depth>>mip,(NSUInteger)1));
  [self copyFromTexture:s sourceSlice:ss+slice sourceLevel:mip sourceOrigin:MTLOriginMake(0,0,0) sourceSize:size
    toTexture:d destinationSlice:ds+slice destinationLevel:dl+level destinationOrigin:MTLOriginMake(0,0,0)];
 }
}
- (void)copyFromTexture:(id<MTLTexture>)s toTexture:(id<MTLTexture>)d {
 if(![self textures:NB_OBJECTS(s,d) count:2])return;
 const NSUInteger levels=MIN(s.mipmapLevelCount,d.mipmapLevelCount),slices=MIN(s.arrayLength,d.arrayLength);
 for(NSUInteger slice=0;slice<slices;slice++)for(NSUInteger level=0;level<levels;level++) {
  MTLSize size=MTLSizeMake(MAX(s.width>>level,(NSUInteger)1),MAX(s.height>>level,(NSUInteger)1),MAX(s.depth>>level,(NSUInteger)1));
  [self copyFromTexture:s sourceSlice:slice sourceLevel:level sourceOrigin:MTLOriginMake(0,0,0) sourceSize:size toTexture:d destinationSlice:slice
       destinationLevel:level destinationOrigin:MTLOriginMake(0,0,0)];
 }
}
- (void)copyFromBuffer:(id<MTLBuffer>)s sourceOffset:(NSUInteger)o sourceBytesPerRow:(NSUInteger)row sourceBytesPerImage:(NSUInteger)image
            sourceSize:(MTLSize)z toTexture:(id<MTLTexture>)d destinationSlice:(NSUInteger)slice destinationLevel:(NSUInteger)level
     destinationOrigin:(MTLOrigin)dO {
 [self copyFromBuffer:s sourceOffset:o sourceBytesPerRow:row sourceBytesPerImage:image sourceSize:z toTexture:d destinationSlice:slice
     destinationLevel:level destinationOrigin:dO options:MTLBlitOptionNone];
}
// options: a depth/stencil texture's one aspect (WebKit's WebGPU copies depth and stencil apart), or PVRTC rows.
- (void)copyFromBuffer:(id<MTLBuffer>)s sourceOffset:(NSUInteger)o sourceBytesPerRow:(NSUInteger)row sourceBytesPerImage:(NSUInteger)image
            sourceSize:(MTLSize)z toTexture:(id<MTLTexture>)d destinationSlice:(NSUInteger)slice destinationLevel:(NSUInteger)level
     destinationOrigin:(MTLOrigin)dO options:(MTLBlitOption)options {
 if(![self buffers:NB_OBJECTS(s) count:1] || ![self textures:NB_OBJECTS(d) count:1])return;
 if(gLogTextures && textureLogTurn()) {
  const NmbTextureDescriptor t=[(NBTexture *)d descriptor];
  GLOG(@"native-metal: texture-log %llu bufferToTexture size %lux%lu origin %lu,%lu level %lu slice %lu | rows %lu image %lu offset %lu "
        @"buffer %lu%s | texture %llux%llu fmt %llu options %llx",(unsigned long long)gTexturesLogged.load(),(unsigned long)z.width,
        (unsigned long)z.height,(unsigned long)dO.x,(unsigned long)dO.y,(unsigned long)level,(unsigned long)slice,(unsigned long)row,
        (unsigned long)image,(unsigned long)o,(unsigned long)[s length],[(NBBuffer *)s wrapped]?" no-copy":"",
        (unsigned long long)t.width,(unsigned long long)t.height,(unsigned long long)t.format,(unsigned long long)t.options);
 }
 if([(NBTexture *)d pvrtc]) {   // PVRTC blocks: decoded from the buffer's contents now, as the copy is encoded
  const uint8_t *contents=(const uint8_t *)[s contents];
  if(!contents){[self.commandBuffer refuse:@"a PVRTC copy from a buffer with no CPU contents"];return;}
  const uint32_t f=[(NBTexture *)d pvrtc];const bool twoBit=f==160 || f==161 || f==164 || f==165;
  const size_t want=pvrtcLevelBytes((uint32_t)z.width,(uint32_t)z.height,twoBit),have=[s length]>o?[s length]-o:0;
  [(NBTexture *)d replacePvrtcRegion:MTLRegionMake2D(dO.x,dO.y,z.width,z.height) mipmapLevel:level slice:slice withBytes:contents+o length:std::min(want,have)];
  return;
 }
 if(dumpMaybe(self.commandBuffer))
  dumpLine(self.commandBuffer,[NSString stringWithFormat:@"blit buffer %lu+%lu rows %lu -> %@ slice %lu level %lu %lu,%lu %lux%lu",(unsigned long)[s length],
           (unsigned long)o,(unsigned long)row,dumpName(d),(unsigned long)slice,(unsigned long)level,(unsigned long)dO.x,(unsigned long)dO.y,
           (unsigned long)z.width,(unsigned long)z.height]);
 const std::array<uint64_t,3> size={z.width,z.height,z.depth},b={dO.x,dO.y,dO.z};
 const uint64_t opts=(uint64_t)options;
 ENCODE([self check:nmb_blit_buffer_to_texture(self.handle,[(NBBuffer *)s handle],o,row,image,size.data(),[(NBTexture *)d handle],slice,level,b.data(),
                                               opts) what:"copyFromBuffer:toTexture:"]);
}
- (void)copyFromTexture:(id<MTLTexture>)s sourceSlice:(NSUInteger)slice sourceLevel:(NSUInteger)level sourceOrigin:(MTLOrigin)so sourceSize:(MTLSize)z
               toBuffer:(id<MTLBuffer>)d destinationOffset:(NSUInteger)o destinationBytesPerRow:(NSUInteger)row destinationBytesPerImage:(NSUInteger)image {
 [self copyFromTexture:s sourceSlice:slice sourceLevel:level sourceOrigin:so sourceSize:z toBuffer:d destinationOffset:o destinationBytesPerRow:row
       destinationBytesPerImage:image options:MTLBlitOptionNone];
}
- (void)copyFromTexture:(id<MTLTexture>)s sourceSlice:(NSUInteger)slice sourceLevel:(NSUInteger)level sourceOrigin:(MTLOrigin)so sourceSize:(MTLSize)z
               toBuffer:(id<MTLBuffer>)d destinationOffset:(NSUInteger)o destinationBytesPerRow:(NSUInteger)row destinationBytesPerImage:(NSUInteger)image
                options:(MTLBlitOption)options {
 if(![self textures:NB_OBJECTS(s) count:1] || ![self buffers:NB_OBJECTS(d) count:1])return;
 if(dumpMaybe(self.commandBuffer))
  dumpLine(self.commandBuffer,[NSString stringWithFormat:@"blit %@ slice %lu level %lu %lu,%lu %lux%lu -> buffer %lu+%lu",dumpName(s),(unsigned long)slice,
           (unsigned long)level,(unsigned long)so.x,(unsigned long)so.y,(unsigned long)z.width,(unsigned long)z.height,(unsigned long)[d length],
           (unsigned long)o]);
 const std::array<uint64_t,3> a={so.x,so.y,so.z},size={z.width,z.height,z.depth};
 const uint64_t opts=(uint64_t)options;
 ENCODE([self check:nmb_blit_texture_to_buffer(self.handle,[(NBTexture *)s handle],slice,level,a.data(),size.data(),[(NBBuffer *)d handle],o,row,image,
                                               opts) what:"copyFromTexture:toBuffer:"]);
}
- (void)generateMipmapsForTexture:(id<MTLTexture>)t {
 if(![self textures:NB_OBJECTS(t) count:1])return;
 // A refusal names the texture's pixel format, type and levels: what decides whether the runtime can filter it.
 const std::string what=[NSString stringWithFormat:@"generateMipmapsForTexture: (pixel format %lu, type %lu, %lu levels)",
                         (unsigned long)t.pixelFormat,(unsigned long)t.textureType,(unsigned long)t.mipmapLevelCount].UTF8String;
 ENCODE([self check:nmb_blit_generate_mipmaps(self.handle,[(NBTexture *)t handle]) what:what.c_str()]);
}
- (void)synchronizeResource:(id<MTLResource>)r {(void)r;}
@end

static void completed(void *context);
static void scheduled(void *context);
// Early completed handlers. The render server starts its next frame from the completed handler of the previous one, so a frame's encoding
// waited for the GPU of the frame before it (interval = GPU time + encode time). The handlers of the server's own render buffers run at submission
// instead; the swap offered by them is held back by the scanout client until the GPU finished everything committed before the offer
// (NBWaitInFlight), and waitUntilCompleted, the resource waits and the real completion work (surface flushes, release) are unchanged.
static bool earlyOn() {return false;}   // reverted: with the handlers early the blur passes read frames that were not finished (i343, i344)
static bool onRenderServerThread() {
 char name[32]={};pthread_getname_np(pthread_self(),name,sizeof name);
 return !strncmp(name,"com.apple.coreanimation",23);
}
extern "C" void NBWaitInFlight(uint64_t beforeUs);
// ---- NATIVE_METAL_DUMP_CB ----
static float dumpHalf(const uint8_t *p) {__fp16 h;memcpy(&h,p,2);return (float)h;}
// A packed unsigned float of `mantissa` mantissa bits and 5 exponent bits (RG11B10Float's channels).
static float dumpSmallFloat(uint32_t bits,int mantissa) {
 const uint32_t m=bits&((1u<<mantissa)-1),e=bits>>mantissa;
 if(e==31)return m?NAN:INFINITY;
 if(!e)return ldexpf((float)m,-14-mantissa);
 return ldexpf(1.0f+(float)m/(float)(1u<<mantissa),(int)e-15);
}
// A texel of `format` as up to four floats (red first); returns its bytes, 0 for a format not decoded here.
static unsigned dumpTexel(uint32_t format,const uint8_t *p,float c[4],unsigned *channels) {
 uint32_t v=0;
 switch(format) {
  case MTLPixelFormatR8Unorm: case MTLPixelFormatR8Unorm_sRGB: *channels=1;c[0]=p[0]/255.f;return 1;
  case MTLPixelFormatR8Uint: *channels=1;c[0]=p[0];return 1;
  case MTLPixelFormatRG8Unorm: case MTLPixelFormatRG8Unorm_sRGB: *channels=2;c[0]=p[0]/255.f;c[1]=p[1]/255.f;return 2;
  case MTLPixelFormatRGBA8Unorm: case MTLPixelFormatRGBA8Unorm_sRGB: *channels=4;for(int i=0;i<4;i++)c[i]=p[i]/255.f;return 4;
  case MTLPixelFormatBGRA8Unorm: case MTLPixelFormatBGRA8Unorm_sRGB:
   *channels=4;c[0]=p[2]/255.f;c[1]=p[1]/255.f;c[2]=p[0]/255.f;c[3]=p[3]/255.f;return 4;
  case MTLPixelFormatR16Unorm: *channels=1;c[0]=*(const uint16_t *)p/65535.f;return 2;
  case MTLPixelFormatR16Uint: *channels=1;c[0]=*(const uint16_t *)p;return 2;
  case MTLPixelFormatRG16Unorm: *channels=2;for(int i=0;i<2;i++)c[i]=((const uint16_t *)p)[i]/65535.f;return 4;
  case MTLPixelFormatRGBA16Unorm: *channels=4;for(int i=0;i<4;i++)c[i]=((const uint16_t *)p)[i]/65535.f;return 8;
  case MTLPixelFormatR16Float: *channels=1;c[0]=dumpHalf(p);return 2;
  case MTLPixelFormatRG16Float: *channels=2;for(int i=0;i<2;i++)c[i]=dumpHalf(p+2*i);return 4;
  case MTLPixelFormatRGBA16Float: *channels=4;for(int i=0;i<4;i++)c[i]=dumpHalf(p+2*i);return 8;
  case MTLPixelFormatR32Float: case MTLPixelFormatDepth32Float: *channels=1;memcpy(c,p,4);return 4;
  case MTLPixelFormatR32Uint: *channels=1;memcpy(&v,p,4);c[0]=(float)v;return 4;
  case MTLPixelFormatRG32Float: *channels=2;memcpy(c,p,8);return 8;
  case MTLPixelFormatRGBA32Float: *channels=4;memcpy(c,p,16);return 16;
  case MTLPixelFormatRGB10A2Unorm: case MTLPixelFormatBGR10A2Unorm: {
   memcpy(&v,p,4);*channels=4;const bool bgr=format==MTLPixelFormatBGR10A2Unorm;
   c[bgr?2:0]=(v&1023)/1023.f;c[1]=((v>>10)&1023)/1023.f;c[bgr?0:2]=((v>>20)&1023)/1023.f;c[3]=(v>>30)/3.f;return 4;
  }
  case MTLPixelFormatRG11B10Float:
   memcpy(&v,p,4);*channels=3;c[0]=dumpSmallFloat(v&0x7ff,6);c[1]=dumpSmallFloat((v>>11)&0x7ff,6);c[2]=dumpSmallFloat(v>>22,5);return 4;
  case MTLPixelFormatRGB9E5Float: {
   memcpy(&v,p,4);*channels=3;const int e=(int)(v>>27)-24;
   c[0]=ldexpf((float)(v&511),e);c[1]=ldexpf((float)((v>>9)&511),e);c[2]=ldexpf((float)((v>>18)&511),e);return 4;
  }
  default: return 0;
 }
}
static void dumpWrite(const char *format,...) {
 va_list args;va_start(args,format);char *text=nullptr;
 const int length=vasprintf(&text,format,args);va_end(args);
 if(length<0 || !text)return;
 fwrite(text,1,(size_t)length,stderr);
 static const bool file=getenv("NATIVE_METAL_DUMP_FILE")!=nullptr;
 if(file && !gCacheRoot.empty()) {
  static std::mutex lock;
  static int fd=-1;
  static size_t written=0;
  static bool stopped=false;
  std::lock_guard<std::mutex> hold(lock);
  if(!stopped) {
   if(fd<0)fd=open((gCacheRoot+"/command-buffer.log").c_str(),O_WRONLY|O_CREAT|O_TRUNC|O_CLOEXEC|O_NOFOLLOW,0600);
   constexpr size_t limit=2*1024*1024;
   const char capped[]="native-metal dump capture limit reached\n";
   const bool fits=(size_t)length<=limit-sizeof capped-written;
   const char *data=fits?text:capped;
   size_t left=fits?(size_t)length:sizeof capped-1;
   while(fd>=0 && left) {
    const ssize_t n=write(fd,data,left);
    if(n<0 && errno==EINTR)continue;
    if(n<=0){close(fd);fd=-1;stopped=true;break;}
    written+=(size_t)n;data+=n;left-=(size_t)n;
   }
   if(!fits && fd>=0){close(fd);fd=-1;stopped=true;}
  }
 }
 static const bool unified=[]{const char *value=getenv("NATIVE_METAL_DUMP_LOG");return value && !strcmp(value,"1");}();
 if(unified) {
  static std::atomic<uint64_t> sequence;
  const uint64_t entry=sequence.fetch_add(1)+1;
  const size_t parts=((size_t)length+511)/512;
  for(size_t part=0;part<parts;++part) {
   const size_t at=part*512;
   std::string chunk(text+at,std::min<size_t>(512,(size_t)length-at));
   os_log(OS_LOG_DEFAULT,"NativeAdrenoMetal CB dump %llu %zu/%zu: %{public}s",(unsigned long long)entry,part+1,parts,chunk.c_str());
  }
 }
 free(text);
}
static void dumpShaderFunction(NBFunction *function) {
 static NSArray<NSString *> *wanted=[]{
  const char *value=getenv("NATIVE_METAL_DUMP_FUNCTIONS");
  return value?[@(value) componentsSeparatedByString:@","]:@[];
 }();
 NSString *name=function.sourceName?:function.name;
 bool selected=false;
 for(NSString *prefix in wanted)if(prefix.length && ([prefix isEqualToString:@"all"] || [name containsString:prefix])){selected=true;break;}
 if(!selected)return;
 static std::mutex lock;static std::unordered_set<std::string> seen;static uint64_t sequence;
 const std::string key=std::to_string((uintptr_t)function.library.bytes)+":"+(name.UTF8String?:"");
 uint64_t entry;
 {std::lock_guard<std::mutex> guard(lock);if(!seen.insert(key).second)return;entry=++sequence;}
 NSData *data=functionBitcode(function);
 if(!data.length || data.length>512*1024){dumpWrite("native-metal dump function %llu %s: unavailable (%lu bytes)\n",
     (unsigned long long)entry,name.UTF8String,(unsigned long)data.length);return;}
 NSString *encoded=[data base64EncodedStringWithOptions:0];
 dumpWrite("native-metal dump function %llu %s: %s\n",(unsigned long long)entry,name.UTF8String,encoded.UTF8String);
}
static void dumpPrint(uint64_t appIndex,NSDictionary *read) {
 NSDictionary *t=read[@"target"];NBTexture *texture=t[@"texture"];const NmbTextureDescriptor d=texture.descriptor;
 NSString *encoder=t[@"encoder"];
 char head[400];
 snprintf(head,sizeof head,"native-metal dump cb %llu: %s%s%s%s texture %s@%p %llux%llu f%llu L%lu S%lu",(unsigned long long)appIndex,
          [t[@"where"] UTF8String],encoder?" (":"",encoder?encoder.UTF8String:"",encoder?")":"",texture.label.length?texture.label.UTF8String:"-",
          (__bridge void *)texture,
          (unsigned long long)d.width,(unsigned long long)d.height,(unsigned long long)d.format,
          (unsigned long)[t[@"level"] unsignedIntegerValue],(unsigned long)[t[@"slice"] unsignedIntegerValue]);
 if(read[@"skip"]){dumpWrite("%s: %s\n",head,[read[@"skip"] UTF8String]);return;}
 const unsigned w=[read[@"w"] unsignedIntValue],rows=[read[@"rows"] unsignedIntValue],bpp=[read[@"bpp"] unsignedIntValue];
 const uint32_t format=[read[@"format"] unsignedIntValue];
 const uint8_t *bytes=(const uint8_t *)[(id<MTLBuffer>)read[@"buffer"] contents];
 if(!bytes){dumpWrite("%s: no readback contents\n",head);return;}
 double sum[4]={},lo[4]={INFINITY,INFINITY,INFINITY,INFINITY},hi[4]={-INFINITY,-INFINITY,-INFINITY,-INFINITY};
 uint64_t finite[4]={},nans=0,infs=0,black=0,texels=0;unsigned channels=1;
 double cell[8][32]={};uint32_t cellCount[8][32]={},cellNan[8][32]={},cellLit[8][32]={};
 for(unsigned r=0;r<rows;r++)for(unsigned x=0;x<w;x++) {
  float c[4]={};dumpTexel(format,bytes+((size_t)r*w+x)*bpp,c,&channels);
  bool nan=false,zero=true;double light=0;unsigned lit=0;
  for(unsigned i=0;i<channels;i++) {
   if(std::isnan(c[i])){nan=true;continue;}
   if(std::isinf(c[i])){infs++;continue;}
   sum[i]+=c[i];finite[i]++;lo[i]=std::min(lo[i],(double)c[i]);hi[i]=std::max(hi[i],(double)c[i]);
   if(c[i]!=0)zero=false;
   if(i<3){light+=c[i];lit++;}
  }
  nans+=nan;texels++;black+=zero && !nan;
  const unsigned gy=std::min(7u,r*8/rows),gx=std::min(31u,x*32/w);
  cellCount[gy][gx]++;cellNan[gy][gx]+=nan;
  if(lit){cell[gy][gx]+=light/lit;if(!zero)cellLit[gy][gx]++;}
 }
 std::string line=head;char part[120];
 for(unsigned i=0;i<channels;i++) {
  if(!finite[i]){snprintf(part,sizeof part," c%u none finite",i);line+=part;continue;}
  snprintf(part,sizeof part," c%u %.4g..%.4g mean %.4g",i,lo[i],hi[i],sum[i]/finite[i]);line+=part;
 }
 snprintf(part,sizeof part,"; nan %llu inf %llu black %.1f%% of %llu",(unsigned long long)nans,(unsigned long long)infs,
          texels?100.0*black/texels:0.0,(unsigned long long)texels);line+=part;
 dumpWrite("%s\n",line.c_str());
 for(unsigned gy=0;gy<8;gy++) {
  char grid[33]={};
  for(unsigned gx=0;gx<32;gx++) {
   const uint32_t n=cellCount[gy][gx];const double mean=n?cell[gy][gx]/n:0;
   grid[gx]=!n?' ':cellNan[gy][gx]?'!':!cellLit[gy][gx]?'.':mean>1?'+':mean<0?'-':(char)('0'+std::min(9,(int)(mean*10)));
  }
  dumpWrite("native-metal dump cb %llu:   |%s|\n",(unsigned long long)appIndex,grid);
 }
 // NATIVE_METAL_DUMP_IMAGE: the whole texture, its rows top down as the format stores them, in base64 lines of 6 KiB.
 if([read[@"image"] boolValue]) {
  NSString *text=[[NSData dataWithBytesNoCopy:(void *)bytes length:(NSUInteger)rows*w*bpp freeWhenDone:NO] base64EncodedStringWithOptions:0];
  const NSUInteger part=8192,parts=(text.length+part-1)/part;
  for(NSUInteger i=0;i<parts;i++)
   dumpWrite("native-metal dump image cb %llu: %s|%ux%u f%u bpp %u|%lu/%lu|%s\n",(unsigned long long)appIndex,[t[@"where"] UTF8String],w,rows,format,bpp,
           (unsigned long)i+1,(unsigned long)parts,[text substringWithRange:NSMakeRange(i*part,std::min(part,text.length-i*part))].UTF8String);
 }
}
// NATIVE_METAL_DUMP_IMAGE=WHERE[,WHERE...]: the NATIVE_METAL_DUMP_CB targets whose place ("pass 7 color 0", "kernel 2 texture 1")
// contains one of these are read back whole and written out (dumpPrint); "all" names every one.
static bool dumpImageWanted(NSString *where) {
 static NSArray<NSString *> *wanted=[]{
  const char *v=getenv("NATIVE_METAL_DUMP_IMAGE");
  return v?[@(v) componentsSeparatedByString:@","]:@[];
 }();
 for(NSString *w in wanted)if(w.length && ([w isEqualToString:@"all"] || [where containsString:w]))return true;
 return false;
}
static NSArray *dumpEncodeReads(NBCommandBuffer *commands,NSArray *targets) {
 id<MTLBlitCommandEncoder> blit=[(id<MTLCommandBuffer>)commands blitCommandEncoder];
 NSMutableArray *reads=[NSMutableArray array];
 for(NSDictionary *t in targets) {
  NBTexture *texture=t[@"texture"];const NmbTextureDescriptor d=texture.descriptor;
  const NSUInteger level=[t[@"level"] unsignedIntegerValue],slice=[t[@"slice"] unsignedIntegerValue];
  float c[4];unsigned channels=0;const uint8_t zero[16]={};
  const unsigned bpp=texture.pvrtc?0:dumpTexel((uint32_t)d.format,zero,c,&channels);
  NSString *skip=!bpp?@"format not read back":d.samples>1?@"multisampled":d.type==MTLTextureType3D?@"3D":
                 texture.storageMode==MTLStorageModeMemoryless?@"memoryless":
                 dumpAtPassEnd() && t[@"store"] && [t[@"store"] unsignedIntegerValue]==MTLStoreActionDontCare?@"store action DontCare":nil;
  if(skip){[reads addObject:@{@"target":t,@"skip":skip}];continue;}
  const NSUInteger w=std::max<NSUInteger>(1,(NSUInteger)d.width>>level),h=std::max<NSUInteger>(1,(NSUInteger)d.height>>level);
  const bool image=dumpImageWanted(t[@"where"]);
  const NSUInteger rows=image?h:std::min<NSUInteger>(h,64),rowBytes=w*bpp;
  id<MTLBuffer> buffer=[gDeviceObject newBufferWithLength:rowBytes*rows options:MTLResourceStorageModeShared];
  if(!buffer){[reads addObject:@{@"target":t,@"skip":@"no readback buffer"}];continue;}
  for(NSUInteger r=0;r<rows;r++)
   [blit copyFromTexture:(id<MTLTexture>)texture sourceSlice:slice sourceLevel:level sourceOrigin:MTLOriginMake(0,(2*r+1)*h/(2*rows),0)
              sourceSize:MTLSizeMake(w,1,1) toBuffer:buffer destinationOffset:r*rowBytes destinationBytesPerRow:rowBytes
              destinationBytesPerImage:rowBytes];
  [reads addObject:@{@"target":t,@"buffer":buffer,@"w":@(w),@"rows":@(rows),@"bpp":@(bpp),@"format":@((uint32_t)d.format),@"image":@(image)}];
 }
 [blit endEncoding];
 return reads;
}
// Snapshot a stored attachment immediately after its encoder, before heap reuse or a later pass can overwrite it.
static void dumpPassSnapshot(NBCommandBuffer *commands,NSArray *targets) {
 if(dumpOnly())targets=[targets filteredArrayUsingPredicate:[NSPredicate predicateWithBlock:^BOOL(NSDictionary *t,NSDictionary *bindings){(void)bindings;
  return dumpImageWanted(t[@"where"]);
 }]];
 if(getenv("NATIVE_METAL_DUMP_TEXT_ONLY") || !targets.count)return;
 if(!commands.dumpPassReads)commands.dumpPassReads=[NSMutableArray array];
 [commands.dumpPassReads addObjectsFromArray:dumpEncodeReads(commands,targets)];
}
// The readback of `source`'s targets, by a command buffer of the plugin's own committed after it on its queue.
static void dumpReadback(NBCommandBuffer *source,uint64_t appIndex) {
 NSArray *targets=[source.dumpTargets copy];
 if(dumpOnly())targets=[targets filteredArrayUsingPredicate:[NSPredicate predicateWithBlock:^BOOL(NSDictionary *t,NSDictionary *bindings){(void)bindings;
  return dumpImageWanted(t[@"where"]);
 }]];
 else dumpWrite("native-metal dump cb %llu: %lu targets, %u passes, %u kernels%s\n",(unsigned long long)appIndex,
              (unsigned long)targets.count,source.dumpPasses,source.dumpKernels,dumpAtPassEnd()?"; pass snapshots":"");
 for(NSString *line in source.dumpLog)dumpWrite("native-metal dump cb %llu: %s\n",(unsigned long long)appIndex,line.UTF8String);
 // Inspect bindings and draw state without issuing any texture readback commands.
 if(getenv("NATIVE_METAL_DUMP_TEXT_ONLY") || dumpAtPassEnd() || !targets.count)return;
 NBCommandBuffer *readback=(NBCommandBuffer *)[(id<MTLCommandQueue>)source.queue commandBuffer];
 if(!readback)return;
 readback.dumpReadback=YES;
 NSArray *reads=dumpEncodeReads(readback,targets);
 [(id<MTLCommandBuffer>)readback addCompletedHandler:^(id<MTLCommandBuffer> done) {
  if(done.error){dumpWrite("native-metal dump cb %llu: readback failed: %s\n",(unsigned long long)appIndex,
                         done.error.localizedDescription.UTF8String);return;}
  for(NSDictionary *read in reads)dumpPrint(appIndex,read);
 }];
 [(id<MTLCommandBuffer>)readback commit];
}

// Scheduling as Metal reports it (schedpace). Metal calls a command buffer scheduled once the GPU has taken it, which on Apple's GPUs
// is at most a few command buffers ahead of the one it completes. iPadOS 27.0.1's WebKit paces a WebGPU canvas on nothing else
// (prepareForDisplay waits for the queue's submitted work to be scheduled, Queue::onSubmittedWorkScheduled; its in-flight frame
// limit and frame pacer came in August 2026). Here the runtime submits at once and the driver queues without limit, so a page
// whose frames take the GPU longer than a refresh queues frame after frame: and the render server, which reads the canvas's
// surface only once the work queued before that writes it is done (the kernel's awaitWriters), waits for all of it. So a command
// buffer's scheduled handlers (and waitUntilScheduled) wait until fewer than depth() command buffers committed before it on its
// queue are still uncompleted; each completion lets the next ones through, in commit order, and none waits longer than
// kPaceCapMs (work that waits for the waiting thread, as an event the CPU signals after waitUntilScheduled, would otherwise never
// end). Not in the render server, whose frames are paced on the display. webgpu-samples' deferredRendering on 5566 (60 ms of GPU
// a frame): 14.6-15 frames shown a second, the render server's reads of the canvas waiting 62 ms on average and 5-15 % of them the
// kernel's whole 100 ms; without the pacing 9.3-9.8, every read waiting the whole 100 ms (WebKit's queue ahead of the canvas).
namespace schedpace {
static constexpr int64_t kPaceCapMs=1000;
static std::atomic<uint64_t> gHeld{0},gCapped{0};
// How many earlier uncompleted command buffers a scheduling waits behind: 3. A/B: while /private/var/ngpu/debug/no-scheduled-pacing
// exists when the process starts, 0 (scheduled at submission, as before); /private/var/ngpu/debug/scheduled-depth, where the
// process may read it, another depth (WebKit's GPU process may not: its sandbox lets it ask whether a file exists, not read it).
static uint32_t depth() {
 static const uint32_t value=[]{
  if(isRenderServer())return 0u;
  if(access("/private/var/ngpu/debug/no-scheduled-pacing",F_OK)==0)return 0u;
  uint32_t v=3;
  if(FILE *file=fopen("/private/var/ngpu/debug/scheduled-depth","r")){unsigned read=0;if(fscanf(file,"%u",&read)==1)v=read;fclose(file);}
  return v;
 }();
 return value;
}
// At commit: list the command buffer on its queue.
static void listed(NBCommandBuffer *commandBuffer) {
 NBQueue *queue=commandBuffer.queue;
 if(!queue || !depth())return;
 std::lock_guard<std::mutex> lock(queue->paceLock);
 queue->paceList.push_back((__bridge void *)commandBuffer);
 commandBuffer->paceListed=true;
}
// The runtime has submitted it: whether its scheduling waits (then a completion before it, or the cap, delivers it).
static bool held(NBCommandBuffer *commandBuffer) {
 NBQueue *queue=commandBuffer.queue;
 if(!queue || !commandBuffer->paceListed)return false;
 {
  std::lock_guard<std::mutex> lock(queue->paceLock);
  const auto &list=queue->paceList;
  const auto at=std::find(list.begin(),list.end(),(__bridge void *)commandBuffer);
  if(at==list.end() || (uint32_t)(at-list.begin())<depth())return false;
  commandBuffer->paceHeld=true;
 }
 gHeld++;
 dispatch_after(dispatch_time(DISPATCH_TIME_NOW,kPaceCapMs*NSEC_PER_MSEC),dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
  bool late=false;
  {
   std::lock_guard<std::mutex> lock(queue->paceLock);
   late=commandBuffer->paceHeld;commandBuffer->paceHeld=false;
  }
  if(late){gCapped++;[commandBuffer deliverScheduled];}
 });
 return true;
}
// At completion (or a local refusal): unlist it; its own held scheduling first (before its completed handlers), then the held ones
// that are now within depth(), in commit order.
static void completed(NBCommandBuffer *commandBuffer) {
 NBQueue *queue=commandBuffer.queue;
 if(!queue || !commandBuffer->paceListed)return;
 bool own=false;
 std::vector<void *> ready;
 {
  std::lock_guard<std::mutex> lock(queue->paceLock);
  auto &list=queue->paceList;
  const auto at=std::find(list.begin(),list.end(),(__bridge void *)commandBuffer);
  if(at!=list.end())list.erase(at);
  commandBuffer->paceListed=false;
  own=commandBuffer->paceHeld;commandBuffer->paceHeld=false;
  for(size_t i=0;i<list.size() && i<depth();i++) {
   NBCommandBuffer *next=(__bridge NBCommandBuffer *)list[i];
   if(next->paceHeld){next->paceHeld=false;ready.push_back(list[i]);}
  }
 }
 if(own)[commandBuffer deliverScheduled];
 // Each listed one is alive until its own completion, which takes the lock this list was made under.
 for(void *next:ready)[(__bridge NBCommandBuffer *)next deliverScheduled];
}
}  // namespace schedpace

// Retain the surface's colour-space description and serialized-property hash with each sample.
@implementation NBCommandBuffer
// IOGPUMetalCommandBuffer's userDictionary: a mutable dictionary per command buffer, which MPS keeps its per-buffer state in (nil lost it).
static char kUserDictionaryKey;
- (id)userDictionary {
 std::lock_guard<std::mutex> lock(_callbackLock);
 NSMutableDictionary *dictionary=objc_getAssociatedObject(self,&kUserDictionaryKey);
 if(!dictionary){dictionary=[NSMutableDictionary dictionary];objc_setAssociatedObject(self,&kUserDictionaryKey,dictionary,OBJC_ASSOCIATION_RETAIN_NONATOMIC);}
 return dictionary;
}
// iPadOS 27: QuartzCore names the tasks a command buffer works for (GPU time attribution), on every buffer; there is no such accounting here.
- (void)setResponsibleTaskIDs:(const void *)ids count:(NSUInteger)count {(void)ids;(void)count;}
- (instancetype)init {
 if((self=[super init])){_schedulingDelivered=false;_scheduledHandlers=[NSMutableArray array];_completedHandlers=[NSMutableArray array];_surfaces=[NSMutableSet set];_writtenSurfaces=[NSMutableSet set];_resourceOwners=[NSMutableSet set];_handlers=dispatch_group_create();_schedulingHandlers=dispatch_group_create();}
 if(self){
  traceNumber=++gFrameNumber;createdUs=nowUs();traceCommandThread(createCpu,createTid);
  earlyEligible=onRenderServerThread();
  if(earlyEligible){pthread_t none=nullptr;gEncodeReference.compare_exchange_strong(none,pthread_self());traceThread(1);}
  FRONT_STAGE(traceNumber,0,1);
 }
 return self;
}
- (void)dealloc {DetailSpan timing(17,(uintptr_t)_handle);[self disown];nmb_command_buffer_release(_handle);}
- (void)own:(id)resource {
 const NSUInteger before=_resourceOwners.count;
 [_resourceOwners addObject:resource];
 if(_resourceOwners.count!=before && [(NBObject *)resource purgeHold:YES])noteLateUse();
}
// The resources go: the command buffer completed, was refused, or was released without a commit.
- (void)disown {
 for(NBObject *resource in _resourceOwners)[resource purgeHold:NO];
 [_resourceOwners removeAllObjects];
}
- (void)watchTexture:(NBTexture *)texture {
 const uint8_t *bytes=texture.surface?(const uint8_t *)IOSurfaceGetBaseAddress(texture.surface):(const uint8_t *)texture.buffer.wrapped;
 const size_t length=(size_t)texture.rowBytes*(size_t)texture.descriptor.height;
 if(!bytes || !length || length>(1u<<20) || self.committed)return;
 if(!_sampled)_sampled=[NSMutableSet set];
 if([_sampled containsObject:texture])return;
 [_sampled addObject:texture];
 watched.push_back({bytes+texture.offset,length,0,texture.surface!=nullptr,(uint32_t)texture.descriptor.width,
                    (uint32_t)texture.descriptor.height,(uint32_t)texture.rowBytes});
}
- (id<MTLCommandQueue>)commandQueue {return (id<MTLCommandQueue>)_queue;}
- (BOOL)retainedReferences {return YES;}
// Protected content is not supported (the runtime's AppleOnlyCall::SetProtectionOptions takes Metal's default only): any other option fails
// the command buffer.
- (uint64_t)protectionOptions {return 0;}
- (void)setProtectionOptions:(uint64_t)options {if(options)[self refuse:[NSString stringWithFormat:@"protection options 0x%llx",options]];}
- (void)refuse:(NSString *)what {
 if(!self.encodeFailure){self.encodeFailure=what;NBLOG(@"native-metal: command buffer refused: %@",what);}
 // Recovery creates a new runtime device; launchd restarts a render server whose retained objects belong to the previous device.
 if([what rangeOfString:@"MadeBeforeRecovery"].location!=NSNotFound)endRenderServerAfterGpuLoss();
}
- (MTLCommandBufferStatus)status {
 if(self.failedLocally)return MTLCommandBufferStatusError;
 // The runtime submits on the committing thread: a commit that submits its own last batch runs the scheduled handlers before
 // nmb_command_buffer_commit returns, and Metal's status reads Scheduled inside them (as its wait returns after them); the frontend's
 // own `submitted` is only set after the call, so the runtime's status answers once scheduling has been delivered.
 if(self.committed && !self.submitted && !_schedulingDelivered)return MTLCommandBufferStatusCommitted;
 return (MTLCommandBufferStatus)nmb_command_buffer_status(_handle);
}
- (NSError *)error {
 if(self.failedLocally)return nbError(self.encodeFailure);
 if(!self.submitted)return nil;
 if(self.status!=MTLCommandBufferStatusError)return nil;
 char text[512]={};nmb_command_buffer_error(_handle,text,sizeof text);
 uint64_t code=nmb_command_buffer_metal_error_code(_handle);
#if TARGET_OS_IPHONE
 // The runtime uses Metal's macOS code 11 for Vulkan DeviceLost. iOS has no
 // removable GPU: this is revoked access after the process's context fault,
 // represented by AccessRevoked (4), not the unavailable DeviceRemoved code.
 if(code==11)code=MTLCommandBufferErrorAccessRevoked;
#endif
 if(code)return [NSError errorWithDomain:MTLCommandBufferErrorDomain code:(NSInteger)code
                              userInfo:@{NSLocalizedDescriptionKey:[NSString stringWithUTF8String:text]}];
 return nbError([NSString stringWithUTF8String:text]);
}
// Debug groups and cache hints name work for tools and the driver's caches; they change nothing the GPU computes here.
- (void)pushDebugGroup:(NSString *)name {(void)name;}
- (void)popDebugGroup {}
- (void)encodeCacheHintTag:(uint64_t)tag resourceGroups:(const id __unsafe_unretained [])groups count:(NSUInteger)count {(void)tag;(void)groups;(void)count;}
- (void)encodeCacheHintFinalize:(uint64_t)tag resourceGroups:(const id __unsafe_unretained [])groups count:(NSUInteger)count {(void)tag;(void)groups;(void)count;}
// The kernel driver's own submission times are not recorded: 0 is Metal's answer where they are unavailable.
- (CFTimeInterval)kernelStartTime {return 0;}
- (CFTimeInterval)kernelEndTime {return 0;}
- (BOOL)commitAndWaitUntilSubmitted {
 self.scheduledOnSubmit=YES;
 if(!self.committed && !onEncodeQueue())
  if(const uint64_t ticket=displayhold::take()){
   holdTicket=ticket;
   displayhold::gTicketed.fetch_add(1,std::memory_order_relaxed);
   [(id<MTLCommandBuffer>)self commit];
   NBCommandBuffer *previous;
   {std::lock_guard<std::mutex> lock(displayhold::gDeferredLock);previous=displayhold::gDeferred;displayhold::gDeferred=self;}
   if(previous)dispatch_group_wait(previous.schedulingHandlers,DISPATCH_TIME_FOREVER);
   return YES;
  }
 displayhold::noteSync();
 [(id<MTLCommandBuffer>)self commit];[self waitUntilScheduled];return !self.failedLocally;
}
- (CFTimeInterval)GPUStartTime {return self.submitted && !self.failedLocally?nmb_command_buffer_gpu_time(_handle,false):0;}
- (CFTimeInterval)GPUEndTime {return self.submitted && !self.failedLocally?nmb_command_buffer_gpu_time(_handle,true):0;}
// An encoder whose runtime half `make` makes, on the encoding thread when that is on. A refused encoder is still an object: its calls
// fail on the null handle and the buffer completes with an error. RenderBox caches the encoder's IMPs with methodForSelector:, and on
// nil it called address 0 (i568: WidgetRenderer_Default crashed eight launches running, then hit its open cap and lost the device).
- (id)encoder:(NBEncoder *)encoder make:(NmbEncoder *(^)(void))make what:(NSString *)what {
 if(self.committed){[self refuse:[what stringByAppendingString:@" after commit"]];return nil;}
 encoder.commandBuffer=self;
 make=[make copy];   // the caller's block literal is on its stack; the encoding thread calls it later
 ENCODE(NmbEncoder *handle=make();
        if(!handle)[self refuse:[NSString stringWithFormat:@"%@: %@",what,lastError()]];
        encoder.handle=handle);
 if([encoder isKindOfClass:[NBComputeEncoder class]])_dumpKernels++;
 if(_dumpPending.count) {
  if(!_dumpTargets)_dumpTargets=[NSMutableArray array];
  [_dumpTargets addObjectsFromArray:_dumpPending];encoder.dumpEntries=_dumpPending;_dumpPending=nil;
 }
 return encoder;
}
- (id<MTLComputeCommandEncoder>)computeCommandEncoder {
 NmbCommandBuffer *handle=_handle;
 return [self encoder:[NBComputeEncoder new] make:^{return nmb_compute_encoder_new(handle);} what:@"computeCommandEncoder"];
}
- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDispatchType:(MTLDispatchType)type {
 // UniXNU-piano: a concurrent encoder's dispatches run serially, as computeCommandEncoderWithDescriptor: already runs a concurrent
 // pass: serial keeps every ordering a concurrent encoder promises (its memoryBarrier calls order nothing more). Refusing it failed the
 // whole command buffer of the clients that ask for one (Core ML, MPSGraph) and gave RenderBox-style callers a nil encoder.
 if(type!=MTLDispatchTypeSerial) {
  static std::atomic<bool> told{false};
  if(!told.exchange(true))NBLOG(@"native-metal: a concurrent compute encoder runs serially");
 }
 return [self computeCommandEncoder];
}
- (id<MTLBlitCommandEncoder>)blitCommandEncoder {
 gBlits++;encodedWork.blits++;
 NmbCommandBuffer *handle=_handle;
 return [self encoder:[NBBlitEncoder new] make:^{return nmb_blit_encoder_new(handle);} what:@"blitCommandEncoder"];
}
// The pass descriptors WebKit's WebGPU begins every compute pass and copy with. Their counter sample buffers (timestamp queries) have
// nothing to sample: the device supports no counter sampling (supportsCounterSampling: answers NO), so one is noted and left out. A
// concurrent compute pass runs serially, which keeps every ordering a concurrent one promises.
static void noteSampleBuffers(id attachments,const char *what) {
 for(NSUInteger k=0;k<4;k++) {
  if(![attachments[k] sampleBuffer])continue;
  static std::atomic<int> told{0};
  if(told.fetch_add(1)<8)NBLOG(@"native-metal: %s with a counter sample buffer: not sampled",what);
  return;
 }
}
- (id<MTLComputeCommandEncoder>)computeCommandEncoderWithDescriptor:(MTLComputePassDescriptor *)d {
 noteSampleBuffers(d.sampleBufferAttachments,"compute pass");
 return [self computeCommandEncoder];
}
- (id<MTLBlitCommandEncoder>)blitCommandEncoderWithDescriptor:(MTLBlitPassDescriptor *)d {
 noteSampleBuffers(d.sampleBufferAttachments,"blit pass");
 return [self blitCommandEncoder];
}
- (id<MTLRenderCommandEncoder>)renderCommandEncoderWithDescriptor:(MTLRenderPassDescriptor *)d {
 NmbRenderPassDescriptor pass={};
 std::vector<SingleSampleCopy> resolveCopies;
 _dumpPasses++;
 if(dumpMaybe(self)) {
  if(!_dumpTargets)_dumpTargets=[NSMutableArray array];
  _dumpPending=[NSMutableArray array];
  for(unsigned i=0;i<8;i++) {
   MTLRenderPassColorAttachmentDescriptor *c=d.colorAttachments[i];
   const NSUInteger before=_dumpPending.count;
   if(c.resolveTexture)dumpNote(self,_dumpPending,c.resolveTexture,c.resolveLevel,c.resolveSlice,
                                [NSString stringWithFormat:@"pass %u resolve %u",_dumpPasses,i]);
   else dumpNote(self,_dumpPending,c.texture,c.level,c.slice,[NSString stringWithFormat:@"pass %u color %u",_dumpPasses,i]);
   if(_dumpPending.count>before)_dumpPending.lastObject[@"store"]=@(c.storeAction);
  }
  dumpNote(self,_dumpPending,d.depthAttachment.texture,d.depthAttachment.level,d.depthAttachment.slice,
           [NSString stringWithFormat:@"pass %u depth",_dumpPasses]);
  // Load 0 don't care, 1 load, 2 clear; store 0 don't care, 1 store, 2 resolve, 3 store and resolve.
  NSMutableString *line=[NSMutableString stringWithFormat:@"pass %u %lux%lu",_dumpPasses,(unsigned long)d.renderTargetWidth,(unsigned long)d.renderTargetHeight];
  auto describe=[&](NSString *name,MTLRenderPassAttachmentDescriptor *a,NSString *clear) {
   if(!a.texture)return;
   [line appendFormat:@"; %@ %@ f%lu %lux%lu%@ load %lu store %lu%@%@",name,dumpName(a.texture),(unsigned long)a.texture.pixelFormat,
    (unsigned long)a.texture.width,(unsigned long)a.texture.height,a.texture.storageMode==MTLStorageModeMemoryless?@" memoryless":@"",
    (unsigned long)a.loadAction,(unsigned long)a.storeAction,a.loadAction==MTLLoadActionClear?clear:@"",
    a.resolveTexture?[@" resolve " stringByAppendingString:dumpName(a.resolveTexture)]:@""];
  };
  for(unsigned i=0;i<8;i++) {
   MTLClearColor c=d.colorAttachments[i].clearColor;
   describe([NSString stringWithFormat:@"c%u",i],d.colorAttachments[i],[NSString stringWithFormat:@" clear %g,%g,%g,%g",c.red,c.green,c.blue,c.alpha]);
  }
  describe(@"depth",d.depthAttachment,[NSString stringWithFormat:@" clear %g",d.depthAttachment.clearDepth]);
  describe(@"stencil",d.stencilAttachment,[NSString stringWithFormat:@" clear %u",d.stencilAttachment.clearStencil]);
  dumpLine(self,line);
 }
 {
  id<MTLTexture> first=d.colorAttachments[0].texture;
  if(first) {
   const uint64_t pixels=(uint64_t)first.width*first.height;
   gPasses++;gPassPixels+=pixels;encodedWork.passes++;encodedWork.pixels+=pixels;
   uint64_t seen=gBiggestPass.load();while(pixels>seen && !gBiggestPass.compare_exchange_weak(seen,pixels)){}
   if(pixels>=2000000)gFullScreenPasses++;
  }
 }
 unsigned traceAttachment=0;
 auto attachment=[&](MTLRenderPassAttachmentDescriptor *a,NmbPassAttachment &out)->bool {
  const unsigned attachmentIndex=traceAttachment++;
  if(!a.texture)return true;
  if(![(id)a.texture isKindOfClass:[NBTexture class]])return false;
  NBTexture *texture=(NBTexture *)a.texture;if(texture.surface){[_surfaces addObject:texture];[_writtenSurfaces addObject:texture];}
  [self own:texture];
  const size_t copiesBefore=resolveCopies.size();
  out.texture=texture.handle;out.level=a.level;out.slice=a.slice;out.depth_plane=a.depthPlane;out.load=a.loadAction;out.store=a.storeAction;
  if(a.resolveTexture) {
   if(![(id)a.resolveTexture isKindOfClass:[NBTexture class]])return false;
   NBTexture *resolve=(NBTexture *)a.resolveTexture;
   [self own:resolve];if(resolve.surface){[_surfaces addObject:resolve];[_writtenSurfaces addObject:resolve];}
   const bool resolves=a.storeAction==MTLStoreActionMultisampleResolve || a.storeAction==MTLStoreActionStoreAndMultisampleResolve;
   if(singleSample()) {
    if(resolves) {
     if(a.loadAction!=MTLLoadActionLoad && a.storeAction==MTLStoreActionMultisampleResolve) {
      // The source is discarded, so draw into the final attachment directly.
      out.texture=resolve.handle;out.level=a.resolveLevel;out.slice=a.resolveSlice;out.depth_plane=a.resolveDepthPlane;
     } else {
      // Load and StoreAndResolve retain the source's contents across passes.
      const uint64_t width=std::max<uint64_t>(1,texture.width>>a.level),height=std::max<uint64_t>(1,texture.height>>a.level);
      const uint64_t layers=d.renderTargetArrayLength?d.renderTargetArrayLength:1;
      for(uint64_t layer=0;layer<layers;layer++)
       resolveCopies.push_back({texture.handle,resolve.handle,a.level,a.slice+layer,a.resolveLevel,a.resolveSlice+layer,
          {0,0,a.depthPlane},{0,0,a.resolveDepthPlane},{width,height,1}});
     }
     out.store=MTLStoreActionStore;
    }
   } else {
    out.resolve_texture=resolve.handle;out.resolve_level=a.resolveLevel;
    out.resolve_slice=a.resolveSlice;out.resolve_depth_plane=a.resolveDepthPlane;
   }
  }
  if(diagOn()) {
   TraceRec rec{};rec.type=16;rec.t0=nowUs();rec.t1=traceNumber;rec.t2=(uintptr_t)out.texture;rec.t3=(uintptr_t)out.resolve_texture;
   rec.a=_dumpPasses;rec.b=attachmentIndex;rec.c=(uint32_t)out.load|((uint32_t)out.store<<8)|((uint32_t)texture.descriptor.samples<<16);
   rec.d=(uint32_t)a.texture.pixelFormat;rec.tid=(uint32_t)texture.width;rec.cpu0=texture.height;
   rec.cpu1=texture.surface?IOSurfaceGetID(texture.surface):0;rec.tid2=(uint32_t)a.texture.sampleCount;tracePush(rec);
  }
  if(freezeWallpaperOn() && attachmentIndex<8) {
   auto output=[&](NBTexture *written) {
    if(written.surface && written.width*written.height>=2000000 &&
       (!self.wallpaperOutput || written.width*written.height>self.wallpaperOutput.width*self.wallpaperOutput.height))
     self.wallpaperOutput=written;
   };
   if(out.store==MTLStoreActionStore || out.store==MTLStoreActionStoreAndMultisampleResolve)
    output(out.texture==texture.handle?texture:(NBTexture *)a.resolveTexture);
   if(out.resolve_texture || resolveCopies.size()>copiesBefore)output((NBTexture *)a.resolveTexture);
  }
  return true;
 };
 for(unsigned i=0;i<8;i++) {
  MTLRenderPassColorAttachmentDescriptor *c=d.colorAttachments[i];
  if(!attachment(c,pass.colors[i])){[self refuse:@"foreign color attachment"];return nil;}
  pass.colors[i].clear[0]=c.clearColor.red;pass.colors[i].clear[1]=c.clearColor.green;pass.colors[i].clear[2]=c.clearColor.blue;pass.colors[i].clear[3]=c.clearColor.alpha;
 }
 if(!attachment(d.depthAttachment,pass.depth) || !attachment(d.stencilAttachment,pass.stencil)){[self refuse:@"foreign depth/stencil attachment"];return nil;}
 pass.depth.clear[0]=d.depthAttachment.clearDepth;pass.stencil.clear[0]=d.stencilAttachment.clearStencil;
 pass.depth.resolve_filter=d.depthAttachment.depthResolveFilter;pass.stencil.resolve_filter=d.stencilAttachment.stencilResolveFilter;
 pass.width=d.renderTargetWidth;pass.height=d.renderTargetHeight;pass.array_length=d.renderTargetArrayLength;pass.samples=singleSample() && d.defaultRasterSampleCount?1:d.defaultRasterSampleCount;
 pass.tile_width=d.tileWidth;pass.tile_height=d.tileHeight;pass.imageblock_sample_length=d.imageblockSampleLength;pass.threadgroup_memory_length=d.threadgroupMemoryLength;
 if(d.visibilityResultBuffer) {
  if(![(id)d.visibilityResultBuffer isKindOfClass:[NBBuffer class]]){[self refuse:@"foreign visibility result buffer"];return nil;}
  [self own:d.visibilityResultBuffer];
  pass.visibility=[(NBBuffer *)d.visibilityResultBuffer handle];
 }
 NmbCommandBuffer *handle=_handle;
 id<MTLRenderCommandEncoder> made=[self encoder:[NBRenderEncoder new] make:^{return nmb_render_encoder_new(handle,&pass);} what:@"renderCommandEncoder"];
 if(made) {
  ((NBRenderEncoder *)made).resolveCopies=std::move(resolveCopies);
  id<MTLTexture> t0=d.colorAttachments[0].texture;
  {
   // tileWidth and tileHeight: the descriptor's, or Metal's default for the pass's samples (32, and 16 at 4 samples).
   const NSUInteger samples=t0?t0.sampleCount:(NSUInteger)pass.samples;
   const uint32_t fallback=samples>=4?16:32;
   ((NBRenderEncoder *)made)->_tileW=d.tileWidth?(uint32_t)d.tileWidth:fallback;
   ((NBRenderEncoder *)made)->_tileH=d.tileHeight?(uint32_t)d.tileHeight:fallback;
  }
  const uint64_t big=t0 && (uint64_t)t0.width*t0.height>=2000000;
  if(big) {
   NBRenderEncoder *encoder=(NBRenderEncoder *)made;
   if([(id)t0 isKindOfClass:[NBTexture class]])if(IOSurfaceRef surface=((NBTexture *)t0).surface) {
    encodedWork.surface=IOSurfaceGetID(surface);encodedWork.seed=IOSurfaceGetSeed(surface);encodedWork.inUse=IOSurfaceIsInUse(surface)?1:0;
   }
   encoder->_targetW=(uint32_t)t0.width;encoder->_targetH=(uint32_t)t0.height;
   encoder->_scissor[0]=encoder->_scissor[1]=0;encoder->_scissor[2]=encoder->_targetW;encoder->_scissor[3]=encoder->_targetH;
  }
  ((NBRenderEncoder *)made).passKey=(t0?(uint64_t)t0.pixelFormat:0)|((uint64_t)d.colorAttachments[0].loadAction<<16)|
   (uint64_t)([(id)t0 isKindOfClass:[NBTexture class]] && ((NBTexture *)t0).surface?1:0)<<18|big<<19;
 }
 return made;
}
- (void)addScheduledHandler:(MTLCommandBufferHandler)block {
 if(!block)return;
 MTLCommandBufferHandler immediate=nil;
 {
  std::lock_guard<std::mutex> lock(_callbackLock);
  if(_schedulingDelivered)immediate=[block copy];
  else{self.scheduledOnSubmit=YES;[_scheduledHandlers addObject:[block copy]];}
 }
 if(immediate)immediate((id<MTLCommandBuffer>)self);
}
- (void)addCompletedHandler:(MTLCommandBufferHandler)block {
 if(!block)return;
 MTLCommandBufferHandler immediate=nil;
 {
  std::lock_guard<std::mutex> lock(_callbackLock);
  if(_completionDelivered)immediate=[block copy];
  else [_completedHandlers addObject:[block copy]];
 }
 if(immediate)immediate((id<MTLCommandBuffer>)self);
}
// Swift's async wait resumes after actual completion and the ordinary completed handlers, including registration after completion.
- (void)__waitUntilCompletedAsync:(MTLCommandBufferHandler)block {
 {
  std::lock_guard<std::mutex> lock(_callbackLock);
  if(!_completionDelivered){
   if(!_completionWaiters)_completionWaiters=[NSMutableArray array];
   [_completionWaiters addObject:[block copy]];return;
  }
 }
 block((id<MTLCommandBuffer>)self);
}
// A drawable (RenderBox's CAMetalLayer path) is presented only when the command buffer actually completed.
- (void)presentDrawable:(id<MTLDrawable>)drawable {self.scheduledOnSubmit=YES;[self addCompletedHandler:^(id<MTLCommandBuffer>cb){if(nmb_should_present_drawable_for_status(cb.status))[drawable present];}];}
- (void)presentDrawable:(id<MTLDrawable>)drawable atTime:(CFTimeInterval)time {self.scheduledOnSubmit=YES;[self addCompletedHandler:^(id<MTLCommandBuffer>cb){if(nmb_should_present_drawable_for_status(cb.status))[drawable presentAtTime:time];}];}
- (void)enqueue {}
- (void)event:(id<MTLEvent>)event value:(uint64_t)value signal:(bool)signal {
 if(![(id)event isKindOfClass:[NBEvent class]]){[self refuse:@"foreign event"];return;}
 if(self.committed){[self refuse:@"event encoded after commit"];return;}
 if(signal){
  std::lock_guard<std::mutex> lock(_callbackLock);
  if(!_encodedSignals)_encodedSignals=[NSMutableArray array];
  [_encodedSignals addObject:@[(NBEvent *)event,@(value)]];
 }
 ENCODE(NmbEvent *handle=[(NBEvent *)event handle];
        if(!(signal?nmb_command_buffer_signal_event(self->_handle,handle,value):nmb_command_buffer_wait_event(self->_handle,handle,value)))
         [self refuse:[NSString stringWithFormat:@"%s: %@",signal?"encodeSignalEvent":"encodeWaitForEvent",lastError()]]);
}
- (void)encodeSignalEvent:(id<MTLEvent>)event value:(uint64_t)value {[self event:event value:value signal:true];}
- (void)encodeWaitForEvent:(id<MTLEvent>)event value:(uint64_t)value {[self event:event value:value signal:false];}
// The runtime has submitted the work: its scheduling, now or once enough of the queue's earlier work completed (schedpace).
- (void)didSchedule {
 displayhold::end(holdTicket);
 {
  const uint64_t took=nowUs()-self.committedUs;
  std::lock_guard<std::mutex> lock(gCommitLock);
  CommitRecord &r=gCommitRing[self.commitIndex%32];
  if(r.index==self.commitIndex)r.scheduledUs=took;
 }
 if(schedpace::held(self))return;
 [self deliverScheduled];
}
// Scheduled handlers, then waitUntilScheduled's waiters, once: on the runtime's scheduled-handler thread, preserving its ordering and
// own-wait deadlock checks, or where a held scheduling was let through. The queue's completionQueue routes completed handlers only.
- (void)deliverScheduled {
 NSArray *handlers;
 {
  std::lock_guard<std::mutex> lock(_callbackLock);
  if(_schedulingDelivered)return;
  _schedulingDelivered=true;handlers=[_scheduledHandlers copy];[_scheduledHandlers removeAllObjects];
 }
 for(MTLCommandBufferHandler block in handlers)block((id<MTLCommandBuffer>)self);
 dispatch_group_leave(_schedulingHandlers);
}
// After completion (or a refusal): invalidate the CPU's view of imported surfaces, then completed handlers, once.
- (void)finish {
 displayhold::abandon(holdTicket);   // a command buffer that never scheduled (a refusal) releases without binding seqno
 schedpace::completed(self);   // its own held scheduling before its completed handlers; the queue's next ones through
 surfacesync::end(surfaceTicket);   // its GPU work is done: a lock of its surfaces waits for it no more
 DetailCommandScope commandScope(traceNumber);
 traceThread(3);
 FRONT_STAGE(traceNumber,self.commitIndex,8);
 const uint64_t flushed=flushSurfaces(_surfaces);
 FRONT_STAGE(traceNumber,self.commitIndex,9,flushed,(uint32_t)_surfaces.count);
 if(_dumpAppIndex) {
  if(self.status==MTLCommandBufferStatusCompleted)for(NSDictionary *read in _dumpPassReads)dumpPrint(_dumpAppIndex,read);
  else dumpWrite("native-metal dump cb %llu: pass snapshots failed: %s\n",(unsigned long long)_dumpAppIndex,self.error.localizedDescription.UTF8String?:"command refused");
  _dumpPassReads=nil;
 }
 if(freezeWallpaperOn() && !self.failedLocally && self.status==MTLCommandBufferStatusCompleted &&
    self.wallpaperOutput && encodedWork.draws) {
  std::lock_guard<std::recursive_mutex> guard(gWallpaperLock);
  if(!gWallpaperFrozenCommand) {
   gWallpaperFrozenOutput=self.wallpaperOutput;gWallpaperFrozenCommand=traceNumber;gWallpaperFrozenAt=nowUs();
   GLOG(@"native-metal: wallpaper frozen after completed command %llu surface %u; later GPU commits remain pending",
        (unsigned long long)traceNumber,IOSurfaceGetID(gWallpaperFrozenOutput.surface));
  }
 }
 // Actual GPU completion (or a local refusal that never submitted) is the
 // release point. A retained completed command must not pin every old frame.
 FRONT_STAGE(traceNumber,self.commitIndex,10);
 NSArray *releaseSurfaces;
 {std::lock_guard<std::mutex> lock(_surfaceUseLock);releaseSurfaces=_surfacesInUse;_surfacesInUse=nil;}
 for(NBTexture *texture in releaseSurfaces)IOSurfaceDecrementUseCount(texture.surface);
 [_surfaces removeAllObjects];[_writtenSurfaces removeAllObjects];[self disown];
 self.wallpaperOutput=nil;
 @synchronized(gInFlight){[gInFlight removeObject:self];}
 // Surfaces this command buffer kept alive may now have no other owner: drop immediately in clients, or after 2 s idle in the render server.
 trimHeldImports(false);
 FRONT_STAGE(traceNumber,self.commitIndex,11);
 const bool failed=self.failedLocally || nmb_command_buffer_status(_handle)!=MTLCommandBufferStatusCompleted;
 // The runtime reports Vulkan's DeviceLost as Metal's code 11 (see -error).
 const bool lost=!self.failedLocally && nmb_command_buffer_metal_error_code(_handle)==11;
 // A local refusal never reaches the runtime's completion: its runtime command buffer, which holds every resource its encoders
 // recorded, goes now, as Metal releases a failed command buffer's resources once it completes with its error, however long the
 // caller keeps the command buffer object. Every later answer of it is the frontend's (failedLocally).
 if(self.failedLocally) {
  std::lock_guard<std::mutex> guard(gRuntimeHandleLock);
  NmbCommandBuffer *handle=_handle;_handle=nullptr;
  nmb_command_buffer_release(handle);
 }
 NSArray *scheduledHandlers=nil;
 NSArray *completedHandlers;
 NSArray *encodedSignals;
 bool leaveScheduling=false;
 {
  std::lock_guard<std::mutex> lock(_callbackLock);
  // A frontend refusal or a failed submission must still run un-delivered scheduled handlers strictly before completed handlers.
  if(!_schedulingDelivered){_schedulingDelivered=true;scheduledHandlers=[_scheduledHandlers copy];[_scheduledHandlers removeAllObjects];leaveScheduling=true;}
  completedHandlers=[_completedHandlers copy];[_completedHandlers removeAllObjects];
  encodedSignals=_encodedSignals;_encodedSignals=nil;
 }
 if(failed) {
  for(NSArray *pair in encodedSignals) {
   NBEvent *event=pair[0];
   uint64_t value=[pair[1] unsignedLongLongValue];
   nmb_event_signal_failed_command(event.handle,value);
  }
 }
 if(!watched.empty()) {
  // A command buffer refused before its commit never hashed its sources.
  for(const WatchedSource &source:watched)
   if(!self.failedLocally && hashSource(source.bytes,source.length)!=source.hash) {
    const uint64_t raced=++gSourcesRaced[source.surface];
    if(raced<=50 || raced%500==0)
     GLOG(@"native-metal: source-race %s %ux%u, rows %u bytes: rewritten while the GPU could read it (%llu of %llu such sources)",
           source.surface?"IOSurface":"no-copy buffer",source.width,source.height,source.row,(unsigned long long)raced,
           (unsigned long long)gSourcesWatched[source.surface].load());
   }
  watched.clear();[_sampled removeAllObjects];
 }
 void (^run)(void)=^{
  FRONT_STAGE(self->traceNumber,self.commitIndex,12);
  DetailCommandScope commandScope(self->traceNumber);
  if(leaveScheduling){
   for(MTLCommandBufferHandler block in scheduledHandlers)block((id<MTLCommandBuffer>)self);
   dispatch_group_leave(self->_schedulingHandlers);
  }
  for(MTLCommandBufferHandler block in completedHandlers){DetailSpan timing(3,(uintptr_t)(__bridge void *)block,blockInvoke(block),true);block((id<MTLCommandBuffer>)self);}
  NSArray *lateCompleted;
  NSArray *waiters;
  {std::lock_guard<std::mutex> lock(self->_callbackLock);self->_completionDelivered=YES;lateCompleted=[self->_completedHandlers copy];[self->_completedHandlers removeAllObjects];waiters=self->_completionWaiters;self->_completionWaiters=nil;}
  for(MTLCommandBufferHandler block in lateCompleted)block((id<MTLCommandBuffer>)self);
  for(MTLCommandBufferHandler block in waiters)block((id<MTLCommandBuffer>)self);
  FRONT_STAGE(self->traceNumber,self.commitIndex,13);
  dispatch_group_leave(self->_handlers);
  if(lost)endRenderServerAfterGpuLoss();
 };
 dispatch_queue_t queue=_queue.completionQueue;
 if(queue)dispatch_async(queue,run);else run();
 FRONT_STAGE(traceNumber,self.commitIndex,14);
}
- (void)commit {
 if(self.committed){NBLOG(@"native-metal: commit twice");return;}
 self.committed=YES;
 self.committedUs=nowUs();
 traceCommandThread(commitCpu,commitTid);
 {
  std::lock_guard<std::mutex> lock(gCommitLock);
  // Assign once under the same lock as publication. A concurrent commit cannot reuse this index.
  const uint32_t index=(uint32_t)(gCommits.fetch_add(1)+1);self.commitIndex=index;
  CommitRecord &r=gCommitRing[index%32];
  r={};r.index=index;r.committedUs=self.committedUs;r.ageUs=self.committedUs-createdUs;r.work=encodedWork;
 }
 dispatch_group_enter(_handlers);
 dispatch_group_enter(_schedulingHandlers);
 @synchronized(gInFlight){[gInFlight addObject:self];}
 schedpace::listed(self);
 // macOS: a cached compositor texture must not keep its IOSurface in use for the texture's life: CAImageQueue cannot retire its
 // displayed slots while IOSurfaceIsInUse stays true, and the lock screen's video decoder pool grew to 44 surfaces (1.2 GB). Every
 // compositor surface, and in-place video imports in other clients, is counted from commit until the GPU completed (failed
 // submissions too), recorded on the caller's thread so queued work is covered before the encoding thread submits it.
 if((kMacOS && isRenderServer()) || ycbcrPlanesInPlace()) {
  NSMutableArray *counted=nil;
  for(NBTexture *texture in _surfaces)
   if(texture.surface) {
    if(!counted)counted=[NSMutableArray array];
    IOSurfaceIncrementUseCount(texture.surface);[counted addObject:texture];
   }
  if(counted){std::lock_guard<std::mutex> lock(_surfaceUseLock);_surfacesInUse=counted;}
 }
 surfaceTicket=surfacesync::begin(_surfaces,_writtenSurfaces);   // before the commit returns: the caller may lock a surface next
 FRONT_STAGE(traceNumber,self.commitIndex,2);
 ENCODE([self submit]);
 encodeFlush();
}
// The runtime's half of a commit, on the encoding thread after the command buffer's encoders.
- (void)submit {
 DetailCommandScope commandScope(traceNumber);
 FRONT_STAGE(traceNumber,self.commitIndex,3);
 std::unique_lock<std::recursive_mutex> wallpaperLock(gWallpaperLock,std::defer_lock);
 if(freezeWallpaperOn()) {
  wallpaperLock.lock();
  if(gWallpaperFrozenCommand) {
   ++gWallpaperParked;
   // gInFlight and the runtime queue lease retain this pending command and its
   // resources. No GPU commit, scheduled callback or completed callback is made.
   return;
  }
  ++gWallpaperAllowed;
 }
 if(!self.encodeFailure) {
  FRONT_STAGE(traceNumber,self.commitIndex,4);
  const uint64_t flushed=flushSurfaces(_surfaces);
  FRONT_STAGE(traceNumber,self.commitIndex,5,flushed,(uint32_t)_surfaces.count);
  if(gLogTextures)dumpSurfacesOnce(_surfaces,_resourceOwners);
  for(WatchedSource &source:watched){source.hash=hashSource(source.bytes,source.length);gSourcesWatched[source.surface]++;}
  surfacesync::awaitWriters(surfaceTicket);   // the render server's reads of other processes' surfaces wait for their writers
  // Completion owns this reference; the runtime orders the non-owning scheduled callback before it.
  void *context=(__bridge_retained void *)self;
  static const bool countAppCommits=dumpDescribes();
  uint64_t appIndex=0;bool capture=false;
  if(countAppCommits && !self.dumpReadback) {
   appIndex=gAppCommits.fetch_add(1)+1;
   const auto range=dumpRange();
   capture=range.first && appIndex>=range.first && appIndex<(uint64_t)range.first+range.second;
  }
  if(capture && dumpAtPassEnd()){self.dumpAppIndex=appIndex;dumpReadback(self,appIndex);}
  FRONT_STAGE(traceNumber,self.commitIndex,6);
  if(((!self.scheduledOnSubmit && !_writtenSurfaces.count) || nmb_command_buffer_set_scheduled_on_submit(_handle,true)) &&
     nmb_command_buffer_on_completed(_handle,completed,context) &&
     nmb_command_buffer_on_scheduled(_handle,scheduled,context) && nmb_command_buffer_commit(_handle)) {
   FRONT_STAGE(traceNumber,self.commitIndex,7);
   self.submitted=YES;
   if(capture && !dumpAtPassEnd())dumpReadback(self,appIndex);
   [self fireEarly];return;
  }
  (void)CFBridgingRelease(context);   // refused registration/commit cannot call the registered handlers
  [self refuse:[@"commit: " stringByAppendingString:lastError()]];
 }
 self.failedLocally=YES;gCommitFailures++;
 self.submitted=YES;
 dispatch_async(dispatch_get_global_queue(QOS_CLASS_DEFAULT,0),^{[self finish];});
}
- (void)fireEarly {
 if(!earlyEligible || encodedWork.passes==0 || !earlyOn())return;
 NSArray *handlers;
 {std::lock_guard<std::mutex> lock(_callbackLock);handlers=[_completedHandlers copy];[_completedHandlers removeAllObjects];}
 if(!handlers.count)return;
 dispatch_queue_t queue=_queue.completionQueue?:dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE,0);
 dispatch_async(queue,^{for(MTLCommandBufferHandler block in handlers)block((id<MTLCommandBuffer>)self);});
}
- (void)waitUntilCompleted {
 if(!self.committed)return;
 encodeDrain();
 const uint64_t began=nowUs();
 // As Metal's waitUntilCompleted: until the command buffer completes, with an error when the GPU was restarted under it (the kernel's
 // hangcheck ends a hang and the client whose work hung sees its device lost), never after a fixed time.
 if(!self.failedLocally && nmb_command_buffer_wait(_handle,0)!=0) {
  gWaitTimeouts++;
  NBLOG(@"native-metal: completion wait failed (status %llu)",(unsigned long long)nmb_command_buffer_status(_handle));
 }
 const uint32_t cpuStart=traceWanted()?threadCpuUs():0;
 dispatch_group_wait(_handlers,DISPATCH_TIME_FOREVER);
 if(traceWanted()) {
  TraceRec rec={};rec.type=2;rec.t0=began;rec.t1=nowUs();rec.tid=threadIdLow();rec.a=(uint32_t)(uintptr_t)__builtin_return_address(0);
  rec.cpu0=cpuStart;rec.cpu1=threadCpuUs();traceNote(rec.tid);tracePush(rec);
 }
 noteWaitCaller((uint64_t)__builtin_return_address(0)&0xfffffffffull,(uint64_t)__builtin_return_address(0),nowUs()-began);
 gTimeWaitCompleted.add(began);
}
- (void)waitUntilScheduled {
 if(!self.committed)return;
 encodeDrain();
 const uint64_t began=nowUs();
 if(!self.failedLocally && !nmb_command_buffer_wait_scheduled(_handle)){
  NBLOG(@"native-metal: waitUntilScheduled refused: %@",lastError());return;
 }
 const uint32_t cpuStart=traceWanted()?threadCpuUs():0;
 dispatch_group_wait(_schedulingHandlers,DISPATCH_TIME_FOREVER);
 if(traceWanted()) {
  TraceRec rec={};rec.type=3;rec.t0=began;rec.t1=nowUs();rec.tid=threadIdLow();rec.a=(uint32_t)(uintptr_t)__builtin_return_address(0);
  rec.cpu0=cpuStart;rec.cpu1=threadCpuUs();traceNote(rec.tid);tracePush(rec);
 }
 gTimeWaitScheduled.add(began);
}
@end
// The scanout client: before it copies an offered frame, the GPU work committed up to then must be done.
extern "C" void NBWaitInFlight(uint64_t beforeUs) {
 if(!earlyOn())return;
 NSArray *pending;@synchronized(gInFlight){pending=gInFlight.allObjects;}
 for(NBCommandBuffer *commandBuffer in pending)
  if(commandBuffer.committed && !commandBuffer.failedLocally && commandBuffer.committedUs<=beforeUs)nmb_command_buffer_wait(commandBuffer.handle,0);
}
static void scheduled(void *context) {[(__bridge NBCommandBuffer *)context didSchedule];}
// The runtime's completion: the command buffer's own reference, taken at commit, is given back here.
static void completed(void *context) {
 gCompleted++;
 NBCommandBuffer *commandBuffer=(__bridge_transfer NBCommandBuffer *)context;
 if(iconMetalTrace() && !commandBuffer.failedLocally &&
    (commandBuffer->encodedWork.draws || commandBuffer->encodedWork.dispatches)) {
  static std::atomic<unsigned> sampled{0};
  if(sampled.load(std::memory_order_relaxed)<8 && sampled.fetch_add(1,std::memory_order_relaxed)<8) {
   const auto &work=commandBuffer->encodedWork;
   char text[88];
   snprintf(text,sizeof(text),"metal-work cb=%u st=%llu pass=%u draw=%u dispatch=%u px=%llu",
     (unsigned)commandBuffer.commitIndex,(unsigned long long)nmb_command_buffer_status(commandBuffer.handle),
     work.passes,work.draws,work.dispatches,(unsigned long long)work.pixels);
   iconMetalText(text);
  }
 }
 {
  const uint64_t took=nowUs()-commandBuffer.committedUs;
  {
   const bool frame=commandBuffer->encodedWork.pixels>=2000000;
   histAdd(frame?gHistFrameGpu:gHistOtherGpu,took);
   if(frame)histAdd(gHistFrameEncode,commandBuffer.committedUs-commandBuffer->createdUs);
  }
  gTimeEncodeToCommit.count++;gTimeEncodeToCommit.total+=took;
  uint64_t seen=gTimeEncodeToCommit.slowest.load();while(took>seen && !gTimeEncodeToCommit.slowest.compare_exchange_weak(seen,took)){}
  std::lock_guard<std::mutex> lock(gCommitLock);
  CommitRecord &r=gCommitRing[commandBuffer.commitIndex%32];
  if(r.index==commandBuffer.commitIndex) {
   r.callbackUs=took;
   if(traceWanted()) {
    traceStartWriter();traceNote(commandBuffer->createTid);
    if(commandBuffer->commitTid!=commandBuffer->createTid)traceNote(commandBuffer->commitTid);
    TraceRec rec={};rec.type=1;rec.idx=r.index;rec.t0=commandBuffer->createdUs;rec.t1=r.committedUs;rec.t2=r.scheduledUs>=0?r.committedUs+(uint64_t)r.scheduledUs:0;
    rec.t3=r.committedUs+took;rec.a=r.work.passes;rec.b=r.work.draws;rec.c=(uint32_t)(r.work.pixels>>10);rec.d=r.work.blits;
    rec.tid=commandBuffer->createTid;rec.cpu0=commandBuffer->createCpu;rec.cpu1=commandBuffer->commitCpu;rec.tid2=commandBuffer->commitTid;
    tracePush(rec);
   }
   if(r.work.passes>0 && r.work.pixels>0) {
    FrameAttribution &a=gAttribution;
    const uint64_t interval=a.prevCommitUs?r.committedUs-a.prevCommitUs:0;
    if(interval && interval<200000) {
     FrameAttribution::Bin &b=a.bins[interval<11000?0:interval<16700?1:interval<33000?2:3];
     b.n++;b.sumI+=interval;b.sumPg+=a.prevCtcUs;b.sumEnc+=r.ageUs;b.sumKpx+=a.prevKpx;
     b.sumRes+=(int64_t)interval-(int64_t)a.prevCtcUs-(int64_t)r.ageUs;
     if(a.prevKpx>30000)b.heavy++;
    }
    a.prevCommitUs=r.committedUs;a.prevCtcUs=took;a.prevKpx=r.work.pixels>>10;
   }
  }
 }
 [commandBuffer finish];
}

@implementation NBQueue
- (instancetype)init {
 if((self=[super init])) {
  std::lock_guard<std::mutex> lock(gPriorityLock);
  gQueuePriorities.add(_priority);auto p=gQueuePriorities.aggregate();nbForwardPriority(p.foreground,p.background);
 }
 return self;
}
- (void)dealloc {
 DetailSpan timing(18,(uintptr_t)_handle);
 nmb_queue_release(_handle);
 std::lock_guard<std::mutex> lock(gPriorityLock);
 gQueuePriorities.remove(_priority);auto p=gQueuePriorities.aggregate();nbForwardPriority(p.foreground,p.background);
}
- (id<MTLCommandBuffer>)commandBuffer {
 dumpNowPoll();
 NmbCommandBuffer *handle=nmb_command_buffer_new(_handle);
 if(!handle){NBLOG(@"native-metal: commandBuffer refused: %@",lastError());return nil;}
 NBCommandBuffer *commandBuffer=[NBCommandBuffer new];commandBuffer.handle=handle;commandBuffer.queue=self;return (id<MTLCommandBuffer>)commandBuffer;
}
- (id<MTLCommandBuffer>)commandBufferWithUnretainedReferences {return [self commandBuffer];}
- (void)setSubmissionQueue:(dispatch_queue_t)queue {(void)queue;}   // submission happens on the caller's thread here
// setCompletionQueue: is the property's setter.
// Forward the current aggregate for this process's shared Vulkan queue.
- (BOOL)updatePriority:(NSUInteger)value background:(BOOL)background {
 if(value>5 || !NBQueuePriorities::valid((uint32_t)value,background))return NO;
 std::lock_guard<std::mutex> lock(gPriorityLock);
 const auto old=_priority;gQueuePriorities.remove(old);
 if(background)_priority.background=(uint32_t)value;else _priority.foreground=(uint32_t)value;
 gQueuePriorities.add(_priority);const auto effective=gQueuePriorities.aggregate();
 const bool accepted=nbForwardPriority(effective.foreground,effective.background);
 if(accepted)return YES;
 gQueuePriorities.remove(_priority);_priority=old;gQueuePriorities.add(old);return NO;
}
- (BOOL)setGPUPriority:(NSUInteger)priority {return [self updatePriority:priority background:NO];}
- (BOOL)setBackgroundGPUPriority:(NSUInteger)priority {return [self updatePriority:priority background:YES];}
- (NSUInteger)getGPUPriority {std::lock_guard<std::mutex> lock(gPriorityLock);return _priority.foreground;}
- (NSUInteger)getBackgroundGPUPriority {std::lock_guard<std::mutex> lock(gPriorityLock);return _priority.background;}
- (id<MTLCommandBuffer>)commandBufferWithDescriptor:(MTLCommandBufferDescriptor *)d {(void)d;return [self commandBuffer];}
@end

// ---- the device ----
template <typename T> static T failWith(NSError **error,NSString *what,T value) {
 static std::atomic<int> told{0};
 if(told.fetch_add(1)<64)NBLOG(@"native-metal: %@ refused: %@",what,lastError());else noteProblem([NSString stringWithFormat:@"%@: %@",what,lastError()]);
 if(error)*error=nbError([NSString stringWithFormat:@"%@: %@",what,lastError()]);
 return value;
}
// Which of QuartzCore's paths asked for a pipeline (int-153: every one was made synchronously on its render thread and no generic pipeline
// was ever asked for): its return addresses as offsets from its image header (header 0x189429000 in the 21H461 cache, so offset +
// 0x189429000 is the address in that image's disassembly), the global feature flags it ORs into every context's flags, and its
// CA_DISABLE_GENERIC_SHADERS, CA_FORCE_GENERIC_SHADERS and CA_DISABLE_PRECOMPILED_PIPELINES debug options (ca_debug_options +0x55..0x57,
// read only where dladdr places that address in QuartzCore).
static std::string quartzCoreCallers() {
 void *frames[24];const int n=backtrace(frames,24);
 std::string out="qc";char item[32];unsigned kept=0;uintptr_t header=0;
 for(int i=0;i<n && kept<8;i++) {
  Dl_info info{};
  if(!dladdr(frames[i],&info) || !info.dli_fname || !strstr(info.dli_fname,"/QuartzCore"))continue;
  header=(uintptr_t)info.dli_fbase;
  snprintf(item,sizeof item," %lx",(unsigned long)((uintptr_t)frames[i]-header));out+=item;++kept;
 }
 // The context's own flags (int-154: the draws never took the generic path, which only bit 18 of MetalContext +0x1a0 or the debug byte
 // can cause, and the debug byte was 0). MetalContext::create_pipeline_state (header +0x143000) saves its caller's x19 at fp-8, and its
 // caller MetalContext::draw keeps `this` in x19: the frame record whose return address is +0x143214 links to that frame. Read with
 // vm_read so a different stack layout reports ctx=? instead of faulting.
 if(header) {
  uintptr_t fp=(uintptr_t)__builtin_frame_address(0),ctx=0;
  for(unsigned depth=0;fp && depth<24;++depth) {
   uintptr_t record[2]={};vm_size_t got=0;
   if(vm_read_overwrite(mach_task_self(),fp,sizeof record,(vm_address_t)record,&got)!=KERN_SUCCESS || got!=sizeof record)break;
   if(record[1]-header==0x143214) {
    uintptr_t saved=0;
    if(record[0] && vm_read_overwrite(mach_task_self(),record[0]-8,sizeof saved,(vm_address_t)&saved,&got)==KERN_SUCCESS)ctx=saved;
    break;
   }
   if(record[0]<=fp)break;
   fp=record[0];
  }
  uint32_t flags[2]={};vm_size_t got=0;
  if(ctx && vm_read_overwrite(mach_task_self(),ctx+0x1a0,4,(vm_address_t)&flags[0],&got)==KERN_SUCCESS &&
     vm_read_overwrite(mach_task_self(),ctx+0xb3c,4,(vm_address_t)&flags[1],&got)==KERN_SUCCESS) {
   snprintf(item,sizeof item," ctx=%x/%x",flags[0],flags[1]);out+=item;
  } else out+=" ctx=?";
 }
 static auto global=(uint32_t (*)(void))dlsym(RTLD_DEFAULT,"CARenderGetGlobalFeatureFlags");
 snprintf(item,sizeof item," global=%x",global?global():0xffffffffu);out+=item;
 if(header) {
  const uintptr_t options=header+(0x1f491b3c5ull-0x189429000ull);
  Dl_info info{};
  if(dladdr((void *)options,&info) && info.dli_fname && strstr(info.dli_fname,"/QuartzCore") && (uintptr_t)info.dli_fbase==header) {
   const volatile uint8_t *b=(const volatile uint8_t *)options;
   snprintf(item,sizeof item," dbg=%u%u%u",b[0],b[1],b[2]);out+=item;
  } else out+=" dbg=?";
 }
 return out;
}
// What a creation cost beyond its wall time (int-156: a translation the host does in 6 ms took 665 ms on the tablet, whose single core is
// as fast): this thread's CPU time (user and system, microseconds) and the task's page faults, page-ins and context switches. A creation
// whose CPU time is near its wall time computed; one whose faults are many paid the 4 KiB fault path; one far below it waited.
struct NBCost {
 uint64_t user=0,system=0;int64_t faults=0,pageins=0,switches=0;
 static NBCost now() {
  NBCost c;thread_basic_info_data_t t{};mach_msg_type_number_t n=THREAD_BASIC_INFO_COUNT;mach_port_t self=mach_thread_self();
  if(thread_info(self,THREAD_BASIC_INFO,(thread_info_t)&t,&n)==KERN_SUCCESS) {
   c.user=(uint64_t)t.user_time.seconds*1000000+t.user_time.microseconds;c.system=(uint64_t)t.system_time.seconds*1000000+t.system_time.microseconds;
  }
  mach_port_deallocate(mach_task_self(),self);
  task_events_info_data_t e{};n=TASK_EVENTS_INFO_COUNT;
  if(task_info(mach_task_self(),TASK_EVENTS_INFO,(task_info_t)&e,&n)==KERN_SUCCESS){c.faults=e.faults;c.pageins=e.pageins;c.switches=e.csw;}
  return c;
 }
 std::string since(const NBCost &b) const {
  char text[128];snprintf(text,sizeof text," cpu=%llu sys=%llu flt=%lld pin=%lld csw=%lld",(unsigned long long)(user+system-b.user-b.system),
      (unsigned long long)(system-b.system),(long long)(faults-b.faults),(long long)(pageins-b.pageins),(long long)(switches-b.switches));
  return text;
 }
};
// One journal line of a render pipeline creation begun at `began` (microseconds), `refused` its refusal or null. The label is the
// caller's name for the pipeline (QuartzCore's: its spec's encoded name).
static void journalRenderPipeline(MTLRenderPipelineDescriptor *d,uint64_t began,const char *refused,const std::string &cost) {
 if(gJournalPath.empty())return;
 const uint64_t ended=nowUs();uint64_t tid=0;pthread_threadid_np(nullptr,&tid);
 char head[256];
 snprintf(head,sizeof head,"R t=%llu tid=%llu main=%d us=%llu ok=%d samples=%lu topo=%lu ds=%lu/%lu",(unsigned long long)((began-gJournalBegan)/1000),
     (unsigned long long)tid,pthread_main_np(),(unsigned long long)(ended-began),refused?0:1,(unsigned long)d.rasterSampleCount,
     (unsigned long)d.inputPrimitiveTopology,(unsigned long)d.depthAttachmentPixelFormat,(unsigned long)d.stencilAttachmentPixelFormat);
 std::string line=head;
 line+=cost;
 line+=" label=";line+=d.label.length?d.label.UTF8String:"-";
 for(unsigned i=0;i<8;i++) {
  MTLRenderPipelineColorAttachmentDescriptor *a=d.colorAttachments[i];if(a.pixelFormat==MTLPixelFormatInvalid)continue;
  snprintf(head,sizeof head," c%u=%lu:%lu:%d:%lu:%lu:%lu:%lu:%lu:%lu",i,(unsigned long)a.pixelFormat,(unsigned long)a.writeMask,(int)a.blendingEnabled,
      (unsigned long)a.sourceRGBBlendFactor,(unsigned long)a.destinationRGBBlendFactor,(unsigned long)a.rgbBlendOperation,(unsigned long)a.sourceAlphaBlendFactor,
      (unsigned long)a.destinationAlphaBlendFactor,(unsigned long)a.alphaBlendOperation);
  line+=head;
 }
 if(MTLVertexDescriptor *v=d.vertexDescriptor)for(unsigned i=0;i<31;i++) {
  MTLVertexAttributeDescriptor *a=v.attributes[i];if(a.format==MTLVertexFormatInvalid)continue;
  MTLVertexBufferLayoutDescriptor *l=v.layouts[a.bufferIndex<31?a.bufferIndex:0];
  snprintf(head,sizeof head," a%u=%lu:%lu:%lu:%lu:%lu:%lu",i,(unsigned long)a.format,(unsigned long)a.offset,(unsigned long)a.bufferIndex,(unsigned long)l.stride,
      (unsigned long)l.stepFunction,(unsigned long)l.stepRate);
  line+=head;
 }
 NBFunction *vf=[(id)d.vertexFunction isKindOfClass:[NBFunction class]]?(NBFunction *)d.vertexFunction:nil;
 NBFunction *ff=[(id)d.fragmentFunction isKindOfClass:[NBFunction class]]?(NBFunction *)d.fragmentFunction:nil;
 line+=" | v ";line+=vf?vf.name.UTF8String:"-";line+=" ";line+=vf?vf.constantsText:"";
 line+=" | f ";line+=ff?ff.name.UTF8String:"-";line+=" ";line+=ff?ff.constantsText:"";
 if(refused){line+=" | refused ";line+=refused;}
 line+=" | ";line+=quartzCoreCallers();
 for(char &c:line)if(c=='\n')c=' ';
 journal(line);
}
// A render pipeline descriptor in the bridge's form; false, with the error, for a function of another device.
// A render descriptor with the storage its linked-function arrays point into (it outlives every call that reads the descriptor).
struct NBRenderDescriptor : NmbRenderPipelineDescriptor {std::vector<NmbFunction *> linked[4];std::vector<NmbDynamicLibrary *> preloaded[2];};
// A stage's preloaded dynamic libraries as handles; false for one of another device.
static bool preloadedHandles(NSArray<id<MTLDynamicLibrary>> *libraries,std::vector<NmbDynamicLibrary *> &out) {
 for(id<MTLDynamicLibrary> l in libraries){if(![(id)l isKindOfClass:[NBDynamicLibrary class]] || ![(NBDynamicLibrary *)l handle])return false;out.push_back([(NBDynamicLibrary *)l handle]);}
 return true;
}
static bool linkedHandles(NSArray<id<MTLFunction>> *functions,std::vector<NmbFunction *> &out);
static bool renderDescriptor(MTLRenderPipelineDescriptor *d,NBRenderDescriptor *p,NSError **error) {
 if(![(id)d.vertexFunction isKindOfClass:[NBFunction class]] || (d.fragmentFunction && ![(id)d.fragmentFunction isKindOfClass:[NBFunction class]])) {
  if(error)*error=nbError(@"foreign function");return false;
 }
 if(![(NBFunction *)d.vertexFunction handle] || (d.fragmentFunction && ![(NBFunction *)d.fragmentFunction handle])) {
  if(error)*error=nbError(@"a Core Image kernel function is only stitched");return false;
 }
 p->vertex=[(NBFunction *)d.vertexFunction handle];p->fragment=d.fragmentFunction?[(NBFunction *)d.fragmentFunction handle]:nullptr;
 // Each stage's visible functions (MTLRenderPipelineDescriptor vertexLinkedFunctions/fragmentLinkedFunctions): RenderBox's fragment
 // functions call custom_blend through them; without them the runtime refused the pipeline (MissingInput LinkedFunction) and the render
 // server aborted in CA::OGL::MetalContext::create_pipeline_state.
 MTLLinkedFunctions *stages[2]={d.vertexLinkedFunctions,d.fragmentLinkedFunctions};
 for(unsigned stage=0;stage<2;++stage) {
  MTLLinkedFunctions *linked=stages[stage];
  if(linked.binaryFunctions.count || linked.groups.count) {
   if(error)*error=nbError(@"render binary/grouped linked functions are not implemented");return false;
  }
  if(!linkedHandles(linked.functions,p->linked[stage*2]) || !linkedHandles(linked.privateFunctions,p->linked[stage*2+1])) {
   if(error)*error=nbError(@"foreign linked function");return false;
  }
 }
 p->vertex_linked=p->linked[0].data();p->vertex_linked_count=p->linked[0].size();
 p->vertex_private_linked=p->linked[1].data();p->vertex_private_linked_count=p->linked[1].size();
 p->fragment_linked=p->linked[2].data();p->fragment_linked_count=p->linked[2].size();
 p->fragment_private_linked=p->linked[3].data();p->fragment_private_linked_count=p->linked[3].size();
 if(!preloadedHandles(d.vertexPreloadedLibraries,p->preloaded[0]) || !preloadedHandles(d.fragmentPreloadedLibraries,p->preloaded[1])) {
  if(error)*error=nbError(@"foreign preloaded library");return false;
 }
 p->vertex_preloaded=p->preloaded[0].data();p->vertex_preloaded_count=p->preloaded[0].size();
 p->fragment_preloaded=p->preloaded[1].data();p->fragment_preloaded_count=p->preloaded[1].size();
 for(unsigned i=0;i<8;i++) {
  MTLRenderPipelineColorAttachmentDescriptor *a=d.colorAttachments[i];
  p->colors[i]={(uint64_t)a.pixelFormat,(uint64_t)a.writeMask,(uint64_t)a.blendingEnabled,(uint64_t)a.sourceRGBBlendFactor,(uint64_t)a.destinationRGBBlendFactor,
      (uint64_t)a.rgbBlendOperation,(uint64_t)a.sourceAlphaBlendFactor,(uint64_t)a.destinationAlphaBlendFactor,(uint64_t)a.alphaBlendOperation};
 }
 p->depth_format=d.depthAttachmentPixelFormat;p->stencil_format=d.stencilAttachmentPixelFormat;p->samples=singleSample()?1:d.rasterSampleCount;
 p->topology=d.inputPrimitiveTopology;p->rasterization=d.rasterizationEnabled;p->indirect=d.supportIndirectCommandBuffers;
 if(MTLVertexDescriptor *v=d.vertexDescriptor) {
  for(unsigned i=0;i<31;i++) {
   MTLVertexAttributeDescriptor *a=v.attributes[i];if(a.format==MTLVertexFormatInvalid)continue;
   p->vertex_inputs=1;p->attributes[i]={(uint64_t)a.format,a.offset,a.bufferIndex};
   if(a.bufferIndex<31){MTLVertexBufferLayoutDescriptor *l=v.layouts[a.bufferIndex];p->layouts[a.bufferIndex]={l.stride,(uint64_t)l.stepFunction,l.stepRate};}
  }
 }
 // A post-tessellation vertex function's pipeline draws patches with the descriptor's tessellation state (GFXBench's Car Chase).
 if(nmb_function_patch_type(p->vertex)!=MTLPatchTypeNone)
  p->tessellation={1,d.maxTessellationFactor,(uint64_t)d.tessellationPartitionMode,(uint64_t)d.tessellationFactorFormat,
      (uint64_t)d.tessellationFactorStepFunction,(uint64_t)d.tessellationOutputWindingOrder,(uint64_t)d.tessellationControlPointIndexType,
      (uint64_t)d.tessellationFactorScaleEnabled};
 if(gDumpTessellation && p->tessellation.tessellates) {
  NSMutableString *line=[NSMutableString stringWithFormat:@"=== native-metal tessellation pipeline %@: vertex %@ fragment %@ patch type %llu control points %llu "
   @"max factor %lu partition %lu factor format %lu step %lu winding %lu index type %lu scale %d\n",d.label,d.vertexFunction.name,d.fragmentFunction.name,
   (unsigned long long)nmb_function_patch_type(p->vertex),(unsigned long long)nmb_function_patch_control_point_count(p->vertex),
   (unsigned long)d.maxTessellationFactor,(unsigned long)d.tessellationPartitionMode,(unsigned long)d.tessellationFactorFormat,
   (unsigned long)d.tessellationFactorStepFunction,(unsigned long)d.tessellationOutputWindingOrder,(unsigned long)d.tessellationControlPointIndexType,
   d.tessellationFactorScaleEnabled];
  if(MTLVertexDescriptor *v=d.vertexDescriptor)for(unsigned i=0;i<31;i++) {
   MTLVertexAttributeDescriptor *a=v.attributes[i];if(a.format==MTLVertexFormatInvalid)continue;
   MTLVertexBufferLayoutDescriptor *l=v.layouts[a.bufferIndex];
   [line appendFormat:@"    attribute %u format %lu offset %lu buffer %lu stride %lu step %lu rate %lu\n",i,(unsigned long)a.format,(unsigned long)a.offset,
    (unsigned long)a.bufferIndex,(unsigned long)l.stride,(unsigned long)l.stepFunction,(unsigned long)l.stepRate];
  }
  dumpText(line);
 }
 return true;
}
// NATIVE_METAL_DUMP_CB: a render pipeline's functions, color formats (b blends, m its write mask), depth format and vertex layout
// (attribute=format@offset/buffer, layout=stride/step/rate), for its draws' lines.
static NSString *renderDumpInfo(MTLRenderPipelineDescriptor *d) {
 if(dumpRange().first) {
  NBFunction *vertex=[(id)d.vertexFunction isKindOfClass:[NBFunction class]]?(NBFunction *)d.vertexFunction:nil;
  NBFunction *fragment=[(id)d.fragmentFunction isKindOfClass:[NBFunction class]]?(NBFunction *)d.fragmentFunction:nil;
  dumpWrite("native-metal dump pipeline %s | v %s source %s %s | f %s source %s %s\n",d.label.UTF8String?:"-",
      vertex.name.UTF8String?:"-",vertex.sourceName.UTF8String?:"-",vertex?vertex.constantsText.c_str():"",
      fragment.name.UTF8String?:"-",fragment.sourceName.UTF8String?:"-",fragment?fragment.constantsText.c_str():"");
  if(vertex)dumpShaderFunction(vertex);if(fragment)dumpShaderFunction(fragment);
 }
 NSMutableString *s=[NSMutableString stringWithFormat:@"%@ v=%@ f=%@",d.label?:@"-",d.vertexFunction.name?:@"-",d.fragmentFunction.name?:@"-"];
 for(unsigned i=0;i<8;i++) {
  MTLRenderPipelineColorAttachmentDescriptor *a=d.colorAttachments[i];if(a.pixelFormat==MTLPixelFormatInvalid)continue;
  [s appendFormat:@" c%u=f%lu%@",i,(unsigned long)a.pixelFormat,a.blendingEnabled?@"b":@""];
  if(a.writeMask!=MTLColorWriteMaskAll)[s appendFormat:@"m%lu",(unsigned long)a.writeMask];
 }
 if(d.depthAttachmentPixelFormat)[s appendFormat:@" d=f%lu",(unsigned long)d.depthAttachmentPixelFormat];
 if(d.stencilAttachmentPixelFormat)[s appendFormat:@" s=f%lu",(unsigned long)d.stencilAttachmentPixelFormat];
 if(d.rasterSampleCount>1)[s appendFormat:@" samples %lu",(unsigned long)d.rasterSampleCount];
 if(!d.rasterizationEnabled)[s appendString:@" no rasterization"];
 if(MTLVertexDescriptor *v=d.vertexDescriptor)for(unsigned i=0;i<31;i++) {
  MTLVertexAttributeDescriptor *a=v.attributes[i];if(a.format==MTLVertexFormatInvalid)continue;
  MTLVertexBufferLayoutDescriptor *l=v.layouts[a.bufferIndex];
  [s appendFormat:@" a%u=%lu@%lu/b%lu=%lu/%lu/%lu",i,(unsigned long)a.format,(unsigned long)a.offset,(unsigned long)a.bufferIndex,
   (unsigned long)l.stride,(unsigned long)l.stepFunction,(unsigned long)l.stepRate];
 }
 return s;
}

// ---- pipeline reflection ----
// The `reflection:` of a pipeline's creation, from the runtime's JSON (nmb_*_pipeline_reflection): subclasses of Metal's own reflection
// classes (MTLArgument, which also answers MTLBinding's selectors, MTLStructType, MTLStructMember, MTLArrayType, MTLPointerType,
// MTLTextureReferenceType and the pipeline reflections), so a caller's class checks pass and a getter not answered here is the base
// class's. GFXBench's NGL engine (Aztec Ruins) reads every uniform's offset and every texture's index from it: without it, it binds
// nothing and every draw reads zeros.
@class NBStructType,NBArrayType,NBPointerType,NBTextureReferenceType;
static NSUInteger reflectionValue(NSDictionary *json,NSString *key) {return [json[key] unsignedIntegerValue];}
static NBStructType *reflectionStruct(NSDictionary *json);
static NBArrayType *reflectionArray(NSDictionary *json);
static NBPointerType *reflectionPointer(NSDictionary *json);
static NBTextureReferenceType *reflectionTexture(NSDictionary *json);
@interface NBTextureReferenceType : MTLTextureReferenceType
@property(nonatomic,strong) NSDictionary *json;
@end
@implementation NBTextureReferenceType
- (MTLDataType)dataType {return MTLDataTypeTexture;}
- (MTLDataType)textureDataType {return (MTLDataType)reflectionValue(_json,@"dataType");}
- (MTLTextureType)textureType {return (MTLTextureType)reflectionValue(_json,@"textureType");}
- (MTLBindingAccess)access {return (MTLBindingAccess)reflectionValue(_json,@"access");}
- (BOOL)isDepthTexture {return [_json[@"depth"] boolValue];}
@end
@interface NBPointerType : MTLPointerType
@property(nonatomic,strong) NSDictionary *json;
@end
@implementation NBPointerType
- (MTLDataType)dataType {return MTLDataTypePointer;}
- (MTLDataType)elementType {return (MTLDataType)reflectionValue(_json,@"elementType");}
- (MTLBindingAccess)access {return (MTLBindingAccess)reflectionValue(_json,@"access");}
- (NSUInteger)alignment {return reflectionValue(_json,@"alignment");}
- (NSUInteger)dataSize {return reflectionValue(_json,@"size");}
- (BOOL)elementIsArgumentBuffer {return [_json[@"argumentBuffer"] boolValue];}
- (MTLStructType *)elementStructType {return (MTLStructType *)reflectionStruct(_json[@"struct"]);}
- (MTLArrayType *)elementArrayType {return (MTLArrayType *)reflectionArray(_json[@"array"]);}
@end
@interface NBArrayType : MTLArrayType
@property(nonatomic,strong) NSDictionary *json;
@end
@implementation NBArrayType
- (MTLDataType)dataType {return MTLDataTypeArray;}
- (MTLDataType)elementType {return (MTLDataType)reflectionValue(_json,@"elementType");}
- (NSUInteger)arrayLength {return reflectionValue(_json,@"length");}
- (NSUInteger)stride {return reflectionValue(_json,@"stride");}
- (NSUInteger)argumentIndexStride {return reflectionValue(_json,@"argumentIndexStride");}
- (MTLStructType *)elementStructType {return (MTLStructType *)reflectionStruct(_json[@"struct"]);}
- (MTLArrayType *)elementArrayType {return (MTLArrayType *)reflectionArray(_json[@"array"]);}
- (MTLPointerType *)elementPointerType {return (MTLPointerType *)reflectionPointer(_json[@"pointer"]);}
- (MTLTextureReferenceType *)elementTextureReferenceType {return (MTLTextureReferenceType *)reflectionTexture(_json[@"texture"]);}
@end
@interface NBStructMember : MTLStructMember
@property(nonatomic,strong) NSDictionary *json;
@end
@implementation NBStructMember
- (NSString *)name {return _json[@"name"];}
- (NSUInteger)offset {return reflectionValue(_json,@"offset");}
- (MTLDataType)dataType {return (MTLDataType)reflectionValue(_json,@"dataType");}
- (NSUInteger)argumentIndex {return reflectionValue(_json,@"argumentIndex");}
- (MTLStructType *)structType {return (MTLStructType *)reflectionStruct(_json[@"struct"]);}
- (MTLArrayType *)arrayType {return (MTLArrayType *)reflectionArray(_json[@"array"]);}
- (MTLPointerType *)pointerType {return (MTLPointerType *)reflectionPointer(_json[@"pointer"]);}
- (MTLTextureReferenceType *)textureReferenceType {return (MTLTextureReferenceType *)reflectionTexture(_json[@"texture"]);}
@end
@interface NBStructType : MTLStructType
@property(nonatomic,strong) NSArray *memberList;
@end
@implementation NBStructType
- (MTLDataType)dataType {return MTLDataTypeStruct;}
- (NSArray<MTLStructMember *> *)members {return _memberList;}
- (MTLStructMember *)memberByName:(NSString *)name {
 for(NBStructMember *member in _memberList)if([member.name isEqualToString:name])return member;
 return nil;
}
@end
static NBStructType *reflectionStruct(NSDictionary *json) {
 if(![json isKindOfClass:[NSDictionary class]])return nil;
 NSMutableArray *members=[NSMutableArray array];
 for(NSDictionary *m in json[@"members"]){NBStructMember *member=[NBStructMember new];member.json=m;[members addObject:member];}
 NBStructType *type=[NBStructType new];type.memberList=members;return type;
}
static NBArrayType *reflectionArray(NSDictionary *json) {
 if(![json isKindOfClass:[NSDictionary class]])return nil;
 NBArrayType *type=[NBArrayType new];type.json=json;return type;
}
static NBPointerType *reflectionPointer(NSDictionary *json) {
 if(![json isKindOfClass:[NSDictionary class]])return nil;
 NBPointerType *type=[NBPointerType new];type.json=json;return type;
}
static NBTextureReferenceType *reflectionTexture(NSDictionary *json) {
 if(![json isKindOfClass:[NSDictionary class]])return nil;
 NBTextureReferenceType *type=[NBTextureReferenceType new];type.json=json;return type;
}
// One argument: MTLArgument's getters, and MTLBinding's (with MTLBufferBinding's, MTLTextureBinding's and MTLThreadgroupBinding's),
// whose `type` values are MTLArgumentType's.
@interface NBArgument : MTLArgument <MTLBinding>
@property(nonatomic,strong) NSDictionary *json;
@property(nonatomic,strong) NBStructType *madeStruct;   // made once: callers walk its members by identity
@end
@implementation NBArgument
- (NSString *)name {return _json[@"name"];}
- (MTLBindingType)type {return (MTLBindingType)reflectionValue(_json,@"type");}
- (MTLBindingAccess)access {return (MTLBindingAccess)reflectionValue(_json,@"access");}
- (NSUInteger)index {return reflectionValue(_json,@"index");}
- (BOOL)isActive {return [_json[@"used"] boolValue];}
- (BOOL)isUsed {return self.isActive;}
- (BOOL)isArgument {return [_json[@"argument"] boolValue];}
- (NSUInteger)bufferAlignment {return reflectionValue(_json[@"buffer"],@"alignment");}
- (NSUInteger)bufferDataSize {return reflectionValue(_json[@"buffer"],@"size");}
- (MTLDataType)bufferDataType {return (MTLDataType)reflectionValue(_json[@"buffer"],@"dataType");}
- (MTLStructType *)bufferStructType {
 if(!_madeStruct)_madeStruct=reflectionStruct(_json[@"buffer"][@"struct"]);
 return _madeStruct;
}
- (MTLPointerType *)bufferPointerType {return (MTLPointerType *)reflectionPointer(_json[@"buffer"][@"pointer"]);}
- (NSUInteger)threadgroupMemoryAlignment {return reflectionValue(_json[@"threadgroup"],@"alignment");}
- (NSUInteger)threadgroupMemoryDataSize {return reflectionValue(_json[@"threadgroup"],@"size");}
- (MTLTextureType)textureType {return (MTLTextureType)reflectionValue(_json[@"texture"],@"textureType");}
- (MTLDataType)textureDataType {return (MTLDataType)reflectionValue(_json[@"texture"],@"dataType");}
- (BOOL)isDepthTexture {return [_json[@"texture"][@"depth"] boolValue];}
- (NSUInteger)arrayLength {return _json[@"texture"]?reflectionValue(_json[@"texture"],@"arrayLength"):1;}
- (NSString *)description {return [NSString stringWithFormat:@"<NBArgument %@ type %lu index %lu>",self.name,(unsigned long)self.type,(unsigned long)self.index];}
@end
// Swift clients cast bindings to their resource protocol before walking type information.
// Keep protocol conformance specific to the binding kind.
@interface NBBufferArgument : NBArgument <MTLBufferBinding>
@property(nonatomic) NmbBufferBinding *binding;
@end
@implementation NBBufferArgument
- (void)dealloc {nmb_buffer_binding_release(_binding);}
@end
@interface NBTextureArgument : NBArgument <MTLTextureBinding>
@end
@implementation NBTextureArgument
@end
@interface NBThreadgroupArgument : NBArgument <MTLThreadgroupBinding>
@end
@implementation NBThreadgroupArgument
@end
@interface NBRenderPipelineReflection : MTLRenderPipelineReflection
@property(nonatomic,strong) NSArray *vertexList,*fragmentList;
@end
@implementation NBRenderPipelineReflection
- (NSArray *)vertexArguments {return _vertexList;}
- (NSArray *)fragmentArguments {return _fragmentList;}
- (NSArray *)tileArguments {return @[];}
- (NSArray *)vertexBindings {return _vertexList;}
- (NSArray *)fragmentBindings {return _fragmentList;}
- (NSArray *)tileBindings {return @[];}
- (NSArray *)objectBindings {return @[];}
- (NSArray *)meshBindings {return @[];}
@end
@interface NBComputePipelineReflection : MTLComputePipelineReflection
@property(nonatomic,strong) NSArray *argumentList;
@end
@implementation NBComputePipelineReflection
- (NSArray *)arguments {return _argumentList;}
- (NSArray *)bindings {return _argumentList;}
@end
// The runtime's JSON as objects (nil, with the reason logged, for a refusal).
static NSDictionary *reflectionJSON(NmbReflection *reflection,const char *what,bool release) {
 if(!reflection){NBLOG(@"native-metal: %s reflection refused: %@",what,lastError());return nil;}
 const char *text=nmb_reflection_json(reflection);
 NSData *data=text?[NSData dataWithBytes:text length:strlen(text)]:nil;
 NSDictionary *json=data?[NSJSONSerialization JSONObjectWithData:data options:0 error:nil]:nil;
 if(release)nmb_reflection_release(reflection);
 if(![json isKindOfClass:[NSDictionary class]]){NBLOG(@"native-metal: %s reflection is not JSON",what);return nil;}
 return json;
}
static NSArray *reflectionArguments(NSArray *bindings,NmbReflection *source,uint32_t stage) {
 NSMutableArray *arguments=[NSMutableArray array];
 for(NSDictionary *b in bindings)if([b isKindOfClass:[NSDictionary class]]) {
  Class kind=[NBArgument class];
  switch((MTLBindingType)reflectionValue(b,@"type")) {
   case MTLBindingTypeBuffer:kind=[NBBufferArgument class];break;
   case MTLBindingTypeTexture:kind=[NBTextureArgument class];break;
   case MTLBindingTypeThreadgroupMemory:kind=[NBThreadgroupArgument class];break;
   default:break;
  }
  NBArgument *argument=[kind new];argument.json=b;
  if(kind==[NBBufferArgument class])
   ((NBBufferArgument *)argument).binding=nmb_reflection_buffer_binding(source,stage,(uint32_t)argument.index);
  [arguments addObject:argument];
 }
 return arguments;
}
// Metal answers a reflection where the options ask for argument or buffer type information.
static bool wantsReflection(MTLPipelineOption options) {return options&(MTLPipelineOptionArgumentInfo|MTLPipelineOptionBufferTypeInfo);}
static id renderReflection(const NmbRenderPipelineDescriptor *p) {
 NmbReflection *source=nmb_render_pipeline_reflection(p);
 NSDictionary *json=reflectionJSON(source,"render pipeline",false);
 if(!json){nmb_reflection_release(source);return nil;}
 NBRenderPipelineReflection *reflection=[NBRenderPipelineReflection new];
 reflection.vertexList=reflectionArguments(json[@"vertex"],source,1);reflection.fragmentList=reflectionArguments(json[@"fragment"],source,2);
 nmb_reflection_release(source);
 return reflection;
}
static id computeReflection(const NmbComputePipelineDescriptor *p) {
 NmbReflection *source=nmb_compute_pipeline_reflection(p);
 NSDictionary *json=reflectionJSON(source,"compute pipeline",false);
 if(!json){nmb_reflection_release(source);return nil;}
 NBComputePipelineReflection *reflection=[NBComputePipelineReflection new];reflection.argumentList=reflectionArguments(json[@"bindings"],source,0);
 nmb_reflection_release(source);
 return reflection;
}

// ---- heaps ----
// Metal heaps over the runtime's: an automatic heap places each resource, a placement heap takes an offset. Resources made from one keep it
// alive (their `heap`); a heap's resources share its storage mode, CPU cache mode and (here) hazard tracking mode.
// DroidVM's texture layout (newTextureLayoutWithDescriptor:isHeapOrBufferBacked:): a block-compressed format's blocks row after row,
// each level after the one before, each slice's chain of levels after the slice before. Its watermark names it, so data ImageIO laid
// out for another GPU's layout is refused rather than read as this one.
typedef struct {uint64_t words[2];} DVMLayoutWatermark;
static bool dvmBlockFormat(MTLPixelFormat format, NSUInteger &bytes, NSUInteger &width, NSUInteger &height) {
 switch(format){
#define DVM_ASTC(W,H) case MTLPixelFormatASTC_##W##x##H##_sRGB: case MTLPixelFormatASTC_##W##x##H##_LDR: case MTLPixelFormatASTC_##W##x##H##_HDR: \
  bytes=16;width=W;height=H;return true;
 DVM_ASTC(4,4) DVM_ASTC(5,4) DVM_ASTC(5,5) DVM_ASTC(6,5) DVM_ASTC(6,6) DVM_ASTC(8,5) DVM_ASTC(8,6) DVM_ASTC(8,8) DVM_ASTC(10,5) DVM_ASTC(10,6)
 DVM_ASTC(10,8) DVM_ASTC(10,10) DVM_ASTC(12,10) DVM_ASTC(12,12)
#undef DVM_ASTC
 case MTLPixelFormatETC2_RGB8: case MTLPixelFormatETC2_RGB8_sRGB: case MTLPixelFormatETC2_RGB8A1: case MTLPixelFormatETC2_RGB8A1_sRGB:
 case MTLPixelFormatEAC_R11Unorm: case MTLPixelFormatEAC_R11Snorm:
 case MTLPixelFormatBC1_RGBA: case MTLPixelFormatBC1_RGBA_sRGB: case MTLPixelFormatBC4_RUnorm: case MTLPixelFormatBC4_RSnorm:
  bytes=8;width=height=4;return true;
 case MTLPixelFormatEAC_RG11Unorm: case MTLPixelFormatEAC_RG11Snorm: case MTLPixelFormatEAC_RGBA8: case MTLPixelFormatEAC_RGBA8_sRGB:
 case MTLPixelFormatBC2_RGBA: case MTLPixelFormatBC2_RGBA_sRGB: case MTLPixelFormatBC3_RGBA: case MTLPixelFormatBC3_RGBA_sRGB:
 case MTLPixelFormatBC5_RGUnorm: case MTLPixelFormatBC5_RGSnorm: case MTLPixelFormatBC6H_RGBFloat: case MTLPixelFormatBC6H_RGBUfloat:
 case MTLPixelFormatBC7_RGBAUnorm: case MTLPixelFormatBC7_RGBAUnorm_sRGB:
  bytes=16;width=height=4;return true;
 default:return false;
 }
}
@interface DVMLinearTextureLayout : NSObject
+ (instancetype)layoutWithDescriptor:(MTLTextureDescriptor *)d;
- (NSUInteger)size;
- (void)upload:(const uint8_t *)memory into:(id<MTLTexture>)texture;
@end
@implementation DVMLinearTextureLayout {
 NSUInteger _block,_bw,_bh,_width,_height,_depth,_levels,_slices,_chain;
}
+ (instancetype)layoutWithDescriptor:(MTLTextureDescriptor *)d {
 NSUInteger bytes=0,width=0,height=0;
 if(!d||!dvmBlockFormat(d.pixelFormat,bytes,width,height))return nil;
 DVMLinearTextureLayout *layout=[self new];
 layout->_block=bytes;layout->_bw=width;layout->_bh=height;
 layout->_width=std::max<NSUInteger>(d.width,1);layout->_height=std::max<NSUInteger>(d.height,1);
 layout->_depth=d.textureType==MTLTextureType3D?std::max<NSUInteger>(d.depth,1):1;
 layout->_levels=std::max<NSUInteger>(d.mipmapLevelCount,1);
 const bool cube=d.textureType==MTLTextureTypeCube||d.textureType==MTLTextureTypeCubeArray;
 layout->_slices=std::max<NSUInteger>(d.arrayLength,1)*(cube?6:1);
 for(NSUInteger level=0;level<layout->_levels;level++)layout->_chain+=[layout imageBytes:level]*[layout levelDepth:level];
 static std::atomic<bool> told{false};
 if(!told.exchange(true))NBLOG(@"native-metal: texture layouts are DroidVM's linear ones (block-compressed formats; format %lu first)",(unsigned long)d.pixelFormat);
 return layout;
}
- (NSUInteger)levelDepth:(NSUInteger)level {return std::max<NSUInteger>(_depth>>level,1);}
- (NSUInteger)blocksAcross:(NSUInteger)level {return (std::max<NSUInteger>(_width>>level,1)+_bw-1)/_bw;}
- (NSUInteger)blocksDown:(NSUInteger)level {return (std::max<NSUInteger>(_height>>level,1)+_bh-1)/_bh;}
- (NSUInteger)rowBytes:(NSUInteger)level {return [self blocksAcross:level]*_block;}
- (NSUInteger)imageBytes:(NSUInteger)level {return [self rowBytes:level]*[self blocksDown:level];}
- (NSUInteger)offsetOfSlice:(NSUInteger)slice level:(NSUInteger)level {
 NSUInteger at=slice*_chain;
 for(NSUInteger l=0;l<level;l++)at+=[self imageBytes:l]*[self levelDepth:l];
 return at;
}
- (NSUInteger)size {return _chain*_slices;}
- (NSUInteger)alignment {return 16384;}
- (MTLSize)copyGranularity {return MTLSizeMake(_bw,_bh,1);}
- (DVMLayoutWatermark)watermark {
 static const char mark[16]={'D','r','o','i','d','V','M',' ','l','i','n','e','a','r',' ','1'};
 DVMLayoutWatermark watermark;
 memcpy(&watermark,mark,sizeof watermark);
 return watermark;
}
- (void)initializeTextureMemory:(void *)memory {(void)memory;}
- (void)finalizeTextureMemory:(void *)memory {(void)memory;}
// The region's blocks between the texture memory and linear bytes (rows of blockBytes, images of rows), clipped to the level.
- (void)move:(MTLRegion)region slice:(NSUInteger)slice level:(NSUInteger)level memory:(uint8_t *)memory linear:(uint8_t *)linear
    rowBytes:(NSUInteger)rowBytes imageBytes:(NSUInteger)imageBytes toMemory:(bool)toMemory {
 if(!memory||!linear||slice>=_slices||level>=_levels)return;
 const NSUInteger across=[self blocksAcross:level],down=[self blocksDown:level],depth=[self levelDepth:level];
 const NSUInteger bx=region.origin.x/_bw,by=region.origin.y/_bh;
 if(bx>=across||by>=down||region.origin.z>=depth)return;
 const NSUInteger bw=std::min((region.origin.x+region.size.width+_bw-1)/_bw,across)-bx;
 const NSUInteger bh=std::min((region.origin.y+region.size.height+_bh-1)/_bh,down)-by;
 const NSUInteger bd=std::min<NSUInteger>(region.origin.z+std::max<NSUInteger>(region.size.depth,1),depth)-region.origin.z;
 const NSUInteger row=[self rowBytes:level],image=[self imageBytes:level];
 uint8_t *base=memory+[self offsetOfSlice:slice level:level];
 for(NSUInteger z=0;z<bd;z++)
  for(NSUInteger y=0;y<bh;y++){
   uint8_t *texel=base+(region.origin.z+z)*image+(by+y)*row+bx*_block;
   uint8_t *line=linear+z*imageBytes+y*rowBytes;
   if(toMemory)memcpy(texel,line,bw*_block);else memcpy(line,texel,bw*_block);
  }
}
- (void)copyFromLinearBytes:(const void *)bytes linearOffset:(NSUInteger)offset linearBytesPerRow:(NSUInteger)rowBytes
       linearBytesPerImage:(NSUInteger)imageBytes toTextureMemory:(void *)memory textureSlice:(NSUInteger)slice
              textureLevel:(NSUInteger)level textureRegion:(MTLRegion)region {
 if(!bytes)return;
 [self move:region slice:slice level:level memory:(uint8_t *)memory linear:(uint8_t *)bytes+offset rowBytes:rowBytes imageBytes:imageBytes toMemory:true];
}
- (void)copyFromTextureMemory:(const void *)memory textureSlice:(NSUInteger)slice textureLevel:(NSUInteger)level textureRegion:(MTLRegion)region
                toLinearBytes:(void *)bytes linearOffset:(NSUInteger)offset linearBytesPerRow:(NSUInteger)rowBytes
          linearBytesPerImage:(NSUInteger)imageBytes {
 if(!bytes)return;
 [self move:region slice:slice level:level memory:(uint8_t *)memory linear:(uint8_t *)bytes+offset rowBytes:rowBytes imageBytes:imageBytes toMemory:false];
}
// Texture memory in this layout copied into a texture, every slice's every level.
- (void)upload:(const uint8_t *)memory into:(id<MTLTexture>)texture {
 for(NSUInteger slice=0;slice<_slices;slice++)
  for(NSUInteger level=0;level<_levels;level++){
   const MTLRegion region=MTLRegionMake3D(0,0,0,std::max<NSUInteger>(_width>>level,1),std::max<NSUInteger>(_height>>level,1),[self levelDepth:level]);
   [texture replaceRegion:region mipmapLevel:level slice:slice withBytes:memory+[self offsetOfSlice:slice level:level]
              bytesPerRow:[self rowBytes:level] bytesPerImage:[self imageBytes:level]];
  }
}
@end
// The deallocator of the memory a texture was made over, run when the texture goes.
@interface DVMMemoryRelease : NSObject
- (instancetype)initWithBytes:(void *)bytes length:(NSUInteger)length deallocator:(void (^)(void *,NSUInteger))deallocator;
@end
@implementation DVMMemoryRelease {
 void *_bytes;NSUInteger _length;void (^_deallocator)(void *,NSUInteger);
}
- (instancetype)initWithBytes:(void *)bytes length:(NSUInteger)length deallocator:(void (^)(void *,NSUInteger))deallocator {
 if((self=[super init])){_bytes=bytes;_length=length;_deallocator=[deallocator copy];}
 return self;
}
- (void)dealloc {DetailSpan timing(21,(uintptr_t)_bytes,blockInvoke(_deallocator),true);if(_deallocator)_deallocator(_bytes,_length);}
@end
static char dvmMemoryReleaseKey;

@interface NBHeap : NBObject
@property(nonatomic) NmbHeap *handle;
@property(nonatomic,strong) NBAsked *asked;   // its bytes in gAskedBytes[2] while it lives
@property(nonatomic) MTLResourceOptions options;
@property(nonatomic) MTLHeapType heapType;
@end
static NmbHeap *heapHandle(id heap) {return [heap isKindOfClass:[NBHeap class]]?[(NBHeap *)heap handle]:nullptr;}
static void countAskedTexture(NBTexture *texture,const NmbTextureDescriptor &descriptor) {
 uint64_t answer[2]={0,0};NmbTextureDescriptor asked=descriptor;
 if(nmb_device_heap_texture_size_and_align(gDevice,&asked,answer))texture.asked=askedToken(0,answer[0],descriptor);
}
@implementation NBHeap {
 uint8_t _purgeCounted;   // as NBBuffer's
}
- (void)dealloc {DetailSpan timing(19,(uintptr_t)_handle);if(_purgeCounted)countPurgeable(_purgeCounted,0,nmb_heap_size(_handle));nmb_heap_release(_handle);}
- (NSUInteger)size {return nmb_heap_size(_handle);}
- (NSUInteger)usedSize {return nmb_heap_used_size(_handle);}
- (NSUInteger)currentAllocatedSize {return nmb_heap_allocated_size(_handle);}
- (NSUInteger)maxAvailableSizeWithAlignment:(NSUInteger)alignment {return nmb_heap_max_available_size(_handle,alignment);}
- (MTLResourceOptions)resourceOptions {return _options;}
- (MTLStorageMode)storageMode {return (MTLStorageMode)((_options&MTLResourceStorageModeMask)>>MTLResourceStorageModeShift);}
- (MTLCPUCacheMode)cpuCacheMode {return (MTLCPUCacheMode)((_options&MTLResourceCPUCacheModeMask)>>MTLResourceCPUCacheModeShift);}
- (MTLHazardTrackingMode)hazardTrackingMode {return (MTLHazardTrackingMode)((_options&MTLResourceHazardTrackingModeMask)>>MTLResourceHazardTrackingModeShift);}
- (MTLHeapType)type {return _heapType;}
- (uint64_t)protectionOptions {return 0;}
- (MTLPurgeableState)setPurgeableState:(MTLPurgeableState)state {
 return notePurgeable(2,nmb_heap_set_purgeable_state(_handle,state),state,[self size],_purgeCounted,"heap");
}
- (id<MTLBuffer>)bufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options offset:(uint64_t)offset {
 NmbBuffer *handle=nmb_heap_new_buffer(_handle,length,options,offset);
 if(!handle){NBLOG(@"native-metal: heap buffer refused: %@",lastError());return nil;}
 NBBuffer *buffer=[NBBuffer new];buffer.handle=handle;buffer.options=options;buffer.parentHeap=(id<MTLHeap>)self;
 buffer.heapOffset=offset==UINT64_MAX?0:offset;return (id<MTLBuffer>)buffer;
}
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options {return [self bufferWithLength:length options:options offset:UINT64_MAX];}
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options offset:(NSUInteger)offset {
 return [self bufferWithLength:length options:options offset:offset];
}
- (id<MTLTexture>)textureWithDescriptor:(MTLTextureDescriptor *)d offset:(uint64_t)offset {
 NmbTextureDescriptor descriptor;if(!textureDescriptor(d,&descriptor))return nil;
 NmbTexture *handle=nmb_heap_new_texture(_handle,&descriptor,offset);
 // An automatic heap promises its textures no shared memory, only a place: one the heap cannot take is made on its own, so the caller
 // (Core Image's intermediate images, iconservicesagent, i-33765e1ad) gets a texture instead of nil, which it dereferenced. A placement
 // heap's texture aliases the memory at its offset; that one stays refused.
 if(!handle) {
  // The tail (what a client's problem row keeps) is the arithmetic: the texture's answered size and alignment against the heap's size,
  // used size and room at that alignment.
  NSString *why=lastError();
  uint64_t answer[2]={0,0};
  (void)nmb_device_heap_texture_size_and_align(gDevice,&descriptor,answer);
  GLOG(@"native-metal: heap texture refused: %@ | fmt %lu %lux%lu L%lu type %lu needs %#llx@%#llx heap %#lx used %#lx room %#lx usage %#lx options %#lx optimized %d descriptor %p",why,
        (unsigned long)d.pixelFormat,(unsigned long)d.width,(unsigned long)d.height,(unsigned long)d.mipmapLevelCount,
        (unsigned long)_heapType,(unsigned long long)answer[0],(unsigned long long)answer[1],(unsigned long)nmb_heap_size(_handle),
        (unsigned long)nmb_heap_used_size(_handle),(unsigned long)nmb_heap_max_available_size(_handle,answer[1]?answer[1]:1),
        (unsigned long)d.usage,(unsigned long)d.resourceOptions,(int)d.allowGPUOptimizedContents,d);
  if(offset!=UINT64_MAX)return nil;
  handle=nmb_texture_new(gDevice,&descriptor);
  if(!handle){NBLOG(@"native-metal: texture (fmt %lu %lux%lu, %lu levels) refused: %@",(unsigned long)d.pixelFormat,(unsigned long)d.width,(unsigned long)d.height,(unsigned long)d.mipmapLevelCount,lastError());return nil;}
  NBTexture *own=[NBTexture new];own.handle=handle;countAskedTexture(own,descriptor);nmb_texture_describe(handle,&descriptor);own.descriptor=descriptor;
  if(isPvrtc(d.pixelFormat))own.pvrtc=(uint32_t)d.pixelFormat;
  own.parentHeap=(id<MTLHeap>)self;return (id<MTLTexture>)own;
 }
 NBTexture *texture=[NBTexture new];texture.handle=handle;nmb_texture_describe(handle,&descriptor);texture.descriptor=descriptor;
 if(isPvrtc(d.pixelFormat))texture.pvrtc=(uint32_t)d.pixelFormat;
 texture.parentHeap=(id<MTLHeap>)self;texture.heapOffset=offset==UINT64_MAX?0:offset;return (id<MTLTexture>)texture;
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)d {return [self textureWithDescriptor:d offset:UINT64_MAX];}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)d offset:(NSUInteger)offset {return [self textureWithDescriptor:d offset:offset];}
@end
// Apple's SPI resource groups name resources for cache hints (encodeCacheHintTag:/Finalize:); a group only keeps its resources alive.
@interface NBResourceGroup : NBObject
@property(nonatomic,strong) NSArray *resources;
@end
@implementation NBResourceGroup
- (BOOL)containsResource:(id<MTLResource>)resource {return [_resources indexOfObjectIdenticalTo:resource]!=NSNotFound;}
@end

// Creation and archive population must use the same complete supported descriptor.
// The handles of a linked-function list, false for one the frontend did not make.
static bool linkedHandles(NSArray<id<MTLFunction>> *functions,std::vector<NmbFunction *> &out) {
 for(id<MTLFunction> f in functions){if(![(id)f isKindOfClass:[NBFunction class]] || ![(NBFunction *)f handle])return false;out.push_back([(NBFunction *)f handle]);}
 return true;
}

// A refused pipeline's function again with every constant it declares and was not given set to zero (nil: not the reason, or no
// library). Counted in gZeroRest.
static unsigned gZeroRest;
static NBFunction *zeroRestFunction(NBFunction *f,NSString *why=lastError()) {
 if(!f.library || ![why containsString:@"FunctionConstant"])return nil;
 NBFunction *rebuilt=(NBFunction *)[f.library nb_newFunctionWithName:f.sourceName?:f.name constantValues:f.constantValues zeroRest:YES error:nil];
 if(rebuilt) {
  if(![f.name isEqualToString:rebuilt.name]) {
   if(rebuilt.handle && !nmb_function_set_specialized_name(rebuilt.handle,f.name.UTF8String))return nil;
   rebuilt.name=f.name;
  }
  gZeroRest++;
 }
 return rebuilt;
}
// The handles `p` points at live in `linked` and `privateLinked`, which outlive its use.
static bool computeDescriptor(MTLComputePipelineDescriptor *d,NmbComputePipelineDescriptor *p,std::vector<NmbFunction *> &linkedStore,
                              std::vector<NmbFunction *> &privateStore,NSError **error,std::vector<NmbDynamicLibrary *> *preloadedStore=nullptr) {
 if(!d || ![(id)d.computeFunction isKindOfClass:[NBFunction class]] || ![(NBFunction *)d.computeFunction handle]){if(error)*error=nbError(@"foreign compute function");return false;}
 // macOS 26 API: asked through the runtime as the other newer descriptor properties here are; @available needs compiler-rt,
 // which this link does not take.
 const SEL requiredSel=@selector(requiredThreadsPerThreadgroup);
 if([d respondsToSelector:requiredSel]) {
  const MTLSize required=((MTLSize (*)(id,SEL))objc_msgSend)(d,requiredSel);
  if(required.width>UINT32_MAX || required.height>UINT32_MAX || required.depth>UINT32_MAX) {
   if(error)*error=nbError(@"required compute threadgroup dimensions exceed the bridge's range");return false;
  }
  p->required_threads[0]=(uint32_t)required.width;
  p->required_threads[1]=(uint32_t)required.height;
  p->required_threads[2]=(uint32_t)required.depth;
 }
 // Metal may materialize empty stage/linked descriptors on access. Preserve the
 // default meaning while refusing state this frontend cannot yet represent.
 MTLStageInputOutputDescriptor *stage=d.stageInputDescriptor;
 bool empty=!stage || (stage.indexType==MTLIndexTypeUInt16 && stage.indexBufferIndex==0);
 for(NSUInteger index=0;stage && index<31;++index) {
  MTLAttributeDescriptor *a=stage.attributes[index];MTLBufferLayoutDescriptor *b=stage.layouts[index];
  empty=empty && a.format==MTLAttributeFormatInvalid && !a.offset && !a.bufferIndex && !b.stride &&
        b.stepFunction==MTLStepFunctionPerVertex && b.stepRate==1;
 }
 if(!empty){if(error)*error=nbError(@"compute stage inputs are not implemented");return false;}
 MTLLinkedFunctions *linked=d.linkedFunctions;
 if(linked.binaryFunctions.count || linked.groups.count || (d.preloadedLibraries.count && !preloadedStore) || d.insertLibraries.count) {
  if(error)*error=nbError(@"compute binary/grouped linked functions and dynamic libraries are not implemented");return false;
 }
 if(preloadedStore) {
  if(!preloadedHandles(d.preloadedLibraries,*preloadedStore)){if(error)*error=nbError(@"foreign preloaded library");return false;}
  p->preloaded=preloadedStore->data();p->preloaded_count=preloadedStore->size();
 }
 if(!linkedHandles(linked.functions,linkedStore) || !linkedHandles(linked.privateFunctions,privateStore)) {
  if(error)*error=nbError(@"foreign linked function");return false;
 }
 p->linked=linkedStore.data();p->linked_count=linkedStore.size();
 p->private_linked=privateStore.data();p->private_linked_count=privateStore.size();
 p->function=[(NBFunction *)d.computeFunction handle];p->max_threads=d.maxTotalThreadsPerThreadgroup;
 p->multiple_of_execution_width=d.threadGroupSizeIsMultipleOfThreadExecutionWidth;p->indirect=d.supportIndirectCommandBuffers;
 p->max_call_stack_depth=d.maxCallStackDepth;p->adding_binary_functions=d.supportAddingBinaryFunctions;
 for(NSUInteger index=0;index<31;++index)p->mutability[index]=d.buffers[index].mutability;
 return true;
}

// ---- binary archives ----
@interface NBBinaryArchive : NBObject
@property(nonatomic) NmbBinaryArchive *handle;
@end
@implementation NBBinaryArchive
- (void)dealloc {DetailSpan timing(20,(uintptr_t)_handle);nmb_binary_archive_release(_handle);}
- (NSUInteger)options {return 0;}
- (BOOL)addRenderPipelineFunctionsWithDescriptor:(MTLRenderPipelineDescriptor *)d error:(NSError **)error {
 auto *p=new NBRenderDescriptor();
 const bool ok=renderDescriptor(d,p,error) && nmb_binary_archive_add_render(_handle,p);delete p;
 if(!ok)return failWith<BOOL>(error,@"archive render pipeline",NO);
 if(error)*error=nil;return YES;
}
- (BOOL)addComputePipelineFunctionsWithDescriptor:(MTLComputePipelineDescriptor *)d error:(NSError **)error {
 NmbComputePipelineDescriptor p={};std::vector<NmbFunction *> linked,privateLinked;
 if(!computeDescriptor(d,&p,linked,privateLinked,error))return NO;
 if(!nmb_binary_archive_add_compute_descriptor(_handle,&p))return failWith<BOOL>(error,@"archive compute pipeline",NO);
 if(error)*error=nil;return YES;
}
- (BOOL)serializeToURL:(NSURL *)url error:(NSError **)error {
 if(!url.isFileURL){if(error)*error=nbError(@"a file URL is required");return NO;}
 if(!nmb_binary_archive_serialize(_handle,url.fileSystemRepresentation))return failWith<BOOL>(error,@"archive serialize",NO);
 if(error)*error=nil;return YES;
}
@end

static bool pipelineArchives(NSArray *list,std::vector<NmbBinaryArchive *> &archives,NSError **error) {
 for(id archive in list) {
  if(![archive isKindOfClass:[NBBinaryArchive class]]){if(error)*error=nbError(@"foreign binary archive");return false;}
  archives.push_back([(NBBinaryArchive *)archive handle]);
 }
 return true;
}

// The target's own _MTLDevice method that writes stitching graphs as the DAG text Metal's compiler reads (the base class of the device).
@protocol NBOriginalStitching
- (NSString *)newDagStringWithGraphs:(NSArray<MTLFunctionStitchingGraph *> *)graphs;
@end
@interface NBArchitecture : NSObject
@end
@implementation NBArchitecture
- (id)driverVersion {return [NSNumber numberWithUnsignedLongLong:0];}
- (unsigned int)versionCombined {return 0;}
- (NSUInteger)cpuType {return 0x0100000C;}   // CPU_TYPE_ARM64
- (NSUInteger)subType {return 0;}
- (NSString *)name {return gName;}
@end
// Metal's own MTLTargetDeviceArchitecture when available (ARM64_E 0x01000013, A830 slice id 0x130 outside Apple's 0x53..0x252),
// else NBArchitecture above so MTLAssetUpgraderD does not abort on a nil targetDeviceArchitecture.
static id nbTargetDeviceArchitecture() {
 Class cls=NSClassFromString(@"MTLTargetDeviceArchitecture");
 if(!cls || !class_respondsToSelector(cls,sel_registerName("setCpuType:")) ||
    !class_respondsToSelector(cls,sel_registerName("setSubType:")) ||
    !class_respondsToSelector(cls,sel_registerName("setDriverVersion:")) ||
    !class_respondsToSelector(cls,sel_registerName("setVersion:")))return [NBArchitecture new];
 id arch=[[cls alloc] init];
 if(!arch)return [NBArchitecture new];
 struct NBArchVersion {unsigned short major;unsigned char minor;unsigned char update;} version={0,0,0};
 ((void (*)(id,SEL,int))objc_msgSend)(arch,sel_registerName("setCpuType:"),0x01000013);
 ((void (*)(id,SEL,int))objc_msgSend)(arch,sel_registerName("setSubType:"),0x130);
 ((void (*)(id,SEL,unsigned long long))objc_msgSend)(arch,sel_registerName("setDriverVersion:"),(unsigned long long)0);
 ((void (*)(id,SEL,struct NBArchVersion))objc_msgSend)(arch,sel_registerName("setVersion:"),version);
 static std::atomic<int> told{0};
 if(told.fetch_add(1)<1)NBLOG(@"native-metal: target device architecture: cpuType %x subType %x",0x01000013,0x130);
 return arch;
}
@interface NBDeviceMethods : NSObject
@end
static void fillBaseLimits(id device);
@implementation NBDeviceMethods
// The frontend provides neither counter sample buffers nor sparse placement.
- (BOOL)supportsCounterSampling:(MTLCounterSamplingPoint)point {(void)point;return NO;}
- (BOOL)supportsPlacementSparse {return NO;}
- (NSString *)name {return gName;}
// MPSCore reads the GPU core count of every Apple GPU family (no count: no MPS device, and its image cache is nil); the Adreno's
// shader processors count as eight cores, which only sizes MPS's kernel choices.
- (NSUInteger)gpuCoreCount {return 8;}
// SPI device properties queried by Blender/frameworks: amplification 8 (MAX_VERTEX_AMPLIFICATION), threadgroup memory 32768
// (Turnip maxComputeSharedMemorySize, freedreno a830 cs_shared_mem_size 32 KiB), large MRT yes (MAX_RTS 8).
- (NSUInteger)maxVertexAmplificationCount {return 8;}
- (NSUInteger)maxComputeThreadgroupMemory {return 32768;}
- (BOOL)isLargeMRTSupported {return YES;}
- (BOOL)supportsComputeCompressedTextureWrite {return NO;}
- (BOOL)supportsConditionalLoadStore {return NO;}
- (id)targetDeviceArchitecture {return nbTargetDeviceArchitecture();}
// A texture over a buffer starts where a linear texture may: the texel-buffer alignment the runtime answers for the linear one.
- (NSUInteger)minimumTextureBufferAlignmentForPixelFormat:(NSUInteger)format {
 return ((NSUInteger (*)(id,SEL,NSUInteger))objc_msgSend)(self,sel_registerName("minimumLinearTextureAlignmentForPixelFormat:"),format);
}
// SPI: the row alignment a read-only texture over an IOSurface needs. Answered unasked it was 0 (a divisor for its callers); a plane
// read only is placed by the same rule as a written one (iosurfaceTextureAlignmentBytes, 16 as on Apple's GPUs). Not the linear
// alignment of RGBA16Float (128): Core Animation refuses a texture over any surface whose rows miss it ("Row bytes (320) not 128
// aligned"), and WebKit's 64-byte BGRA8 layers then draw nothing.
- (NSUInteger)iosurfaceReadOnlyTextureAlignmentBytes {
 return ((NSUInteger (*)(id,SEL))objc_msgSend)(self,sel_registerName("iosurfaceTextureAlignmentBytes"));
}
- (uint64_t)registryID {return gRegistryID;}
- (NSUInteger)maxBufferLength {return nmb_device_max_buffer_length(gDevice);}
- (BOOL)hasUnifiedMemory {return YES;}
- (BOOL)respondsToSelector:(SEL)selector {
 if(selector==sel_registerName("targetDeviceInfo"))return NO;   // the inherited _MTLDevice one, NULL without IOGPU
 return [super respondsToSelector:selector];
}
// Core Image's CIMetalDeviceGetLimits reads both (Apple's GPU devices answer them; _MTLDevice does not): without them every CIContext
// creation threw and iconservicesagent aborted while rasterizing symbol glyphs. The GPU has no memory of its own; it shares the system's.
- (uint64_t)dedicatedMemorySize {return 0;}
- (uint64_t)sharedMemorySize {return [NSProcessInfo processInfo].physicalMemory;}
- (BOOL)isLowPower {return NO;}
- (BOOL)isRemovable {return NO;}
- (BOOL)isHeadless {return NO;}
// A legacy feature set is a family at an OS release, answered as that family: iOS_GPUFamilyN_vM is AppleN, macOS_GPUFamily1 and 2 are Mac1
// and Mac2, and macOS_ReadWriteTextureTier2 is the read-write texture tier. The base implementation reads Apple GPU tables this device has not.
- (BOOL)supportsFeatureSet:(MTLFeatureSet)set {
 static const uint8_t families[]={1,2,1,2,3,1,2,3,1,2,3,4,1,2,3,4,5};   // MTLFeatureSet_iOS_GPUFamily1_v1 (0) to iOS_GPUFamily5_v1 (16)
 if((NSUInteger)set<sizeof families)return [(id<MTLDevice>)self supportsFamily:(MTLGPUFamily)(MTLGPUFamilyApple1+families[set]-1)];
 switch((NSUInteger)set) {
 case 10000: case 10001: case 10003: case 10004: case 10005:   // macOS_GPUFamily1_v1 to v4, macOS_GPUFamily2_v1
  return [(id<MTLDevice>)self supportsFamily:MTLGPUFamilyMac2];
 case 10002: return [(id<MTLDevice>)self readWriteTextureSupport]>=MTLReadWriteTextureTier2;   // macOS_ReadWriteTextureTier2
 default: return NO;
 }
}
// The original discovery (_MTLAddDevice) runs these four on every device it registers. The target's own versions fill the base class's limits
// and feature tables from a hardware profile (`featureProfile`, `indirectArgumentBufferCapabilities`, a table of Apple GPUs) that this device
// has not got: running them would claim an Apple GPU's capabilities. They are empty here, so a limit or feature the runtime measured is answered
// by this file's own answers (installAnswers) and any other stays the base class's neutral 0/NO. Nothing is claimed that nothing measured.
// The limits are the exception to "empty": some system code reads the base class's limits structure itself instead of asking the getters
// (fillBaseLimits below), so the measured answers are written into it.
- (void)initLimits {fillBaseLimits(self);}
- (void)initFeatureQueries {}
- (void)initGPUFamilySupport {}
- (void)initWorkarounds {}
- (NSString *)productName {return gName;}
- (NSString *)vendorName {char name[64]={};nmb_device_vendor_name(gDevice,name,sizeof name);return [NSString stringWithUTF8String:name];}
- (MTLSize)maxThreadsPerThreadgroup {
 uint64_t s[3]={};if(!nmb_device_max_threads_per_threadgroup(gDevice,s))NBLOG(@"native-metal: maxThreadsPerThreadgroup: %@",lastError());
 return MTLSizeMake(s[0],s[1],s[2]);
}
- (NSMethodSignature *)methodSignatureForSelector:(SEL)selector {
 NSMethodSignature *signature=[super methodSignatureForSelector:selector];
 return signature?signature:missingSignature(self,selector);
}
- (void)forwardInvocation:(NSInvocation *)invocation {answerMissing(invocation);}
- (id<MTLEvent>)newEvent {
 NmbEvent *handle=nmb_event_new(gDevice,false);if(!handle)return nil;
 NBEvent *event=[NBEvent new];event.handle=handle;return (id<MTLEvent>)event;
}
- (id<MTLSharedEvent>)newSharedEvent {
 NmbEvent *handle=nmb_event_new(gDevice,true);if(!handle)return nil;
 NBSharedEvent *event=[NBSharedEvent new];event.handle=handle;return (id<MTLSharedEvent>)event;
}
// The options only choose Apple's event storage; the event is the same.
- (id<MTLSharedEvent>)newSharedEventWithOptions:(NSInteger)options {(void)options;return [(id<MTLDevice>)self newSharedEvent];}
- (id<MTLFence>)newFence {
 NmbFence *handle=nmb_fence_new(gDevice);if(!handle)return nil;
 NBFence *fence=[NBFence new];fence.handle=handle;return (id<MTLFence>)fence;
}
- (NSUInteger)currentAllocatedSize {return nmb_device_current_allocated_size(gDevice);}
- (NSUInteger)recommendedMaxWorkingSetSize {
 // A process's cache budget is a quarter of the RAM exposed by the selected board.
 uint64_t bytes=0;size_t size=sizeof bytes;
 if(sysctlbyname("hw.memsize",&bytes,&size,nullptr,0))return 256ull<<20;
 return (NSUInteger)std::min<uint64_t>(bytes/4,2ull<<30);
}
- (id<MTLCommandQueue>)newCommandQueue {
 NmbQueue *handle=nmb_queue_new(gDevice);if(!handle){NBLOG(@"native-metal: command queue refused: %@",lastError());return nil;}
 if(iconMetalTrace()) {static std::atomic<bool> seen{false};if(!seen.exchange(true))iconMetalText("metal-queue allocated from client MTLDevice");}
 NBQueue *queue=[NBQueue new];queue.handle=handle;return (id<MTLCommandQueue>)queue;
}
- (id<MTLHeap>)newHeapWithDescriptor:(MTLHeapDescriptor *)d {
 if(!d)return nil;
 NmbHeap *handle=nmb_heap_new(gDevice,d.type,d.size,(uint64_t)d.resourceOptions);
 if(!handle){NBLOG(@"native-metal: heap refused: %@",lastError());return nil;}
 NBHeap *heap=[NBHeap new];heap.handle=handle;heap.options=d.resourceOptions;heap.heapType=d.type;
 {NmbTextureDescriptor none={};heap.asked=askedToken(2,nmb_heap_size(handle),none);}return (id<MTLHeap>)heap;
}
// A descriptor the runtime refuses answers {0, 0}, as Metal answers one it makes no texture of.
- (MTLSizeAndAlign)heapTextureSizeAndAlignWithDescriptor:(MTLTextureDescriptor *)d {
 NmbTextureDescriptor descriptor;uint64_t answer[2]={0,0};
 if(textureDescriptor(d,&descriptor)&&!nmb_device_heap_texture_size_and_align(gDevice,&descriptor,answer))
  NBLOG(@"native-metal: heap texture size (fmt %lu %lux%lu, %lu levels) refused: %@",(unsigned long)d.pixelFormat,(unsigned long)d.width,(unsigned long)d.height,(unsigned long)d.mipmapLevelCount,lastError());
 if(iconMetalTrace()) {
  static std::atomic<unsigned> queries{0};
  if(queries.fetch_add(1)<64)GLOG(@"native-metal: heap query fmt %lu %lux%lu L%lu usage %#lx options %#lx optimized %d -> %#llx@%#llx descriptor %p",
      (unsigned long)d.pixelFormat,(unsigned long)d.width,(unsigned long)d.height,(unsigned long)d.mipmapLevelCount,
      (unsigned long)d.usage,(unsigned long)d.resourceOptions,(int)d.allowGPUOptimizedContents,
      (unsigned long long)answer[0],(unsigned long long)answer[1],d);
 }
 return (MTLSizeAndAlign){answer[0],answer[1]};
}
- (MTLSizeAndAlign)heapBufferSizeAndAlignWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
 uint64_t answer[2]={0,0};
 if(!nmb_device_heap_buffer_size_and_align(gDevice,length,(uint64_t)options,answer))NBLOG(@"native-metal: heap buffer size refused: %@",lastError());
 return (MTLSizeAndAlign){answer[0],answer[1]};
}
- (id)newResourceGroupFromResources:(const id __unsafe_unretained [])resources count:(NSUInteger)count {
 NBResourceGroup *group=[NBResourceGroup new];
 NSMutableArray *held=[NSMutableArray arrayWithCapacity:count];
 for(NSUInteger i=0;i<count;i++)if(resources[i])[held addObject:resources[i]];
 group.resources=held;return group;
}
// Apple's texture layout is not known: a block-compressed format's layout and a texture over memory in it are DroidVM's own
// (DVMLinearTextureLayout); any other format is refused, with the reason, rather than answered with a guessed shape.
- (id<MTLTexture>)newTextureWithBytesNoCopy:(void *)bytes length:(NSUInteger)length descriptor:(MTLTextureDescriptor *)d deallocator:(void (^)(void *,NSUInteger))deallocator {
 DVMLinearTextureLayout *layout=[DVMLinearTextureLayout layoutWithDescriptor:d];
 if(layout && length==0)length=layout.size;
 if(!layout||!bytes||length<layout.size){
  NBLOG(@"native-metal: newTextureWithBytesNoCopy:length:descriptor:deallocator: is made only over DroidVM's layout of a block-compressed format (format %lu, %lu bytes)",
        (unsigned long)d.pixelFormat,(unsigned long)length);
  return nil;
 }
 MTLTextureDescriptor *shared=[d copy];
 shared.storageMode=MTLStorageModeShared;
 id<MTLTexture> texture=[(id<MTLDevice>)self newTextureWithDescriptor:shared];
 if(!texture)return nil;
 [layout upload:(const uint8_t *)bytes into:texture];
 if(deallocator)objc_setAssociatedObject(texture,&dvmMemoryReleaseKey,[[DVMMemoryRelease alloc] initWithBytes:bytes length:length deallocator:deallocator],
                                         OBJC_ASSOCIATION_RETAIN_NONATOMIC);
 return texture;
}
- (id)newTextureLayoutWithDescriptor:(MTLTextureDescriptor *)d isHeapOrBufferBacked:(BOOL)backed {
 (void)backed;
 DVMLinearTextureLayout *layout=[DVMLinearTextureLayout layoutWithDescriptor:d];
 if(!layout)NBLOG(@"native-metal: newTextureLayoutWithDescriptor:isHeapOrBufferBacked: has no layout for format %lu (Apple's is not known)",(unsigned long)d.pixelFormat);
 return layout;
}
- (id<MTLCommandQueue>)newCommandQueueWithMaxCommandBufferCount:(NSUInteger)count {
 NmbQueue *handle=nmb_queue_new_with_max_command_buffer_count(gDevice,count);
 if(!handle){NBLOG(@"native-metal: command queue refused: %@",lastError());return nil;}
 if(iconMetalTrace()) {static std::atomic<bool> seen{false};if(!seen.exchange(true))iconMetalText("metal-queue allocated from client MTLDevice");}
 NBQueue *queue=[NBQueue new];queue.handle=handle;return (id<MTLCommandQueue>)queue;
}
// Metal 3.2 (macOS 15+, MTLDevice.h): _MTLDevice's default returns nil; logState is not implemented here.
- (id<MTLCommandQueue>)newCommandQueueWithDescriptor:(id)descriptor {
 if(!descriptor)return nil;
 static SEL maxCountSel=sel_registerName("maxCommandBufferCount");
 const NSUInteger count=[descriptor respondsToSelector:maxCountSel]
  ?((NSUInteger (*)(id,SEL))objc_msgSend)(descriptor,maxCountSel):0;
 return count?[(id<MTLDevice>)self newCommandQueueWithMaxCommandBufferCount:count]
             :[(id<MTLDevice>)self newCommandQueue];
}
- (id<MTLBuffer>)newBufferWithLength:(NSUInteger)length options:(MTLResourceOptions)options {
 NmbBuffer *handle=nmb_buffer_new(gDevice,length,options,nullptr);
 if(!handle){NBLOG(@"native-metal: buffer refused: %@",lastError());return nil;}
 NBBuffer *buffer=[NBBuffer new];buffer.handle=handle;buffer.options=options;
 {NmbTextureDescriptor none={};none.options=options;buffer.asked=askedToken(1,length,none);}
 return (id<MTLBuffer>)buffer;
}
- (id<MTLBuffer>)newBufferWithBytes:(const void *)bytes length:(NSUInteger)length options:(MTLResourceOptions)options {
 if(!bytes)return nil;
 NmbBuffer *handle=nmb_buffer_new(gDevice,length,options,bytes);
 if(!handle){NBLOG(@"native-metal: buffer refused: %@",lastError());return nil;}
 NBBuffer *buffer=[NBBuffer new];buffer.handle=handle;buffer.options=options;
 {NmbTextureDescriptor none={};none.options=options;buffer.asked=askedToken(1,length,none);}
 return (id<MTLBuffer>)buffer;
}
- (id<MTLBuffer>)newBufferWithBytesNoCopy:(void *)pointer length:(NSUInteger)length options:(MTLResourceOptions)options deallocator:(void (^)(void *,NSUInteger))deallocator {
 void *context=deallocator?(__bridge_retained void *)[deallocator copy]:nullptr;
 NmbBuffer *handle=nmb_buffer_new_no_copy_releasing(gDevice,pointer,length,options,context?releaseBlock:nullptr,context);
 if(!handle) {
  if(context)(void)(__bridge_transfer id)context;
  NBLOG(@"native-metal: no-copy buffer refused: %@",lastError());return nil;
 }
 gNoCopyAll++;if(context)gNoCopyMade++;
 NBBuffer *buffer=[NBBuffer new];buffer.handle=handle;buffer.options=options;buffer.wrapped=pointer;
 return (id<MTLBuffer>)buffer;
}
- (BOOL)supportsBufferWithIOSurface {return YES;}
- (id<MTLBuffer>)newBufferWithIOSurface:(IOSurfaceRef)surface {
 void *base=nullptr;size_t allocation=0,bytes=0;
 if(!validateIOSurfaceBacking(surface,&base,&allocation,&bytes)) {
  if(surface)NBLOG(@"native-metal: surface buffer refused: invalid IOSurface base=%p alloc=%zu",IOSurfaceGetBaseAddress(surface),IOSurfaceGetAllocSize(surface));
  return nil;
 }
 NmbBuffer *handle=nmb_buffer_new_no_copy_releasing(gDevice,base,bytes,MTLResourceStorageModeShared,releaseSurface,(void *)CFRetain(surface));
 if(!handle){CFRelease(surface);NBLOG(@"native-metal: surface buffer refused: %@",lastError());return nil;}
 gSurfaceImportsMade++;
 NBBuffer *buffer=[NBBuffer new];buffer.handle=handle;buffer.options=MTLResourceStorageModeShared;buffer.importedSurface=surface;buffer.surfaceLength=allocation;
 return (id<MTLBuffer>)buffer;
}
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)d {
 NmbTextureDescriptor descriptor;if(!textureDescriptor(d,&descriptor))return nil;
 NmbTexture *handle=nmb_texture_new(gDevice,&descriptor);noteFormat((uint32_t)descriptor.format,handle!=nullptr);
 if(gLogTextures && textureLogTurn())
  GLOG(@"native-metal: texture-log %llu texture %llux%llu fmt %llu type %llu levels %llu usage %llx options %llx %s",
        (unsigned long long)gTexturesLogged.load(),(unsigned long long)descriptor.width,(unsigned long long)descriptor.height,
        (unsigned long long)descriptor.format,(unsigned long long)descriptor.type,(unsigned long long)descriptor.levels,
        (unsigned long long)descriptor.usage,(unsigned long long)descriptor.options,handle?"made":"REFUSED");
 if(!handle){NBLOG(@"native-metal: texture (fmt %lu %lux%lu, %lu levels) refused: %@",(unsigned long)d.pixelFormat,(unsigned long)d.width,(unsigned long)d.height,(unsigned long)d.mipmapLevelCount,lastError());return nil;}
 NBTexture *texture=[NBTexture new];texture.handle=handle;countAskedTexture(texture,descriptor);nmb_texture_describe(handle,&descriptor);
 texture.descriptor=descriptor;
 if(isPvrtc(d.pixelFormat))texture.pvrtc=(uint32_t)d.pixelFormat;
 return (id<MTLTexture>)texture;
}
// The surface's pages are the texels: its mapping in this process is imported without a copy (pinned by the kernel, mapped into the GPU's
// 4 KiB context by Turnip), so every process that imports the surface renders and samples the same memory.
- (id<MTLTexture>)newTextureWithDescriptor:(MTLTextureDescriptor *)d iosurface:(IOSurfaceRef)surface plane:(NSUInteger)plane {
 // A planar surface (Apple's lossless-compressed BGRA spelling has one plane, video formats two) is imported whole; the texture starts at
 // the plane's own address and rows. Only a plain surface has no planes, and then only plane 0 exists.
 const size_t planes=surface?IOSurfaceGetPlaneCount(surface):0;
 if(!surface || !d || (planes?plane>=planes:plane!=0)){refuseSurface(1,surface,d,plane,0,0);return nil;}
 // Where the runtime reads 4:2:0 planes in place (ycbcrPlanesInPlace), YCBCR8_420_2P and YCBCR10_420_2P (500, 505) over plane 0 go to
 // it, neither converted on the CPU nor refused; so do RGB8_420_2P and RGB10_420_2P (540, 543), read as codes in place:
 // WallpaperAerialsExtension's 4480x3088 RGB10_420_2P frames, refused before, left the login and lock screen a flat colour.
 const bool inPlace=ycbcrPlanesInPlace() && plane==0 && (d.pixelFormat==500 || d.pixelFormat==505 || d.pixelFormat==540 || d.pixelFormat==543);
 if(inPlace){static std::atomic<unsigned> made;if(made++<4)NBLOG(@"native-metal: surface texture %lux%lu YCbCr format %lu read in place",(unsigned long)d.width,(unsigned long)d.height,(unsigned long)d.pixelFormat);}
 if(id<MTLTexture> converted=inPlace?nil:convertedYCbCrTexture(self,d,surface,plane))return converted;
 const uint64_t rotation=textureRotation(d);if(rotation<5)gSurfaceRotations[rotation]++;
 if(planes)gSurfacePlanar++;
 void *base=nullptr;size_t allocation=0,bytes=0;
 if(!validateIOSurfaceBacking(surface,&base,&allocation,&bytes)){refuseSurface(2,surface,d,plane,(uintptr_t)IOSurfaceGetBaseAddress(surface),0);return nil;}
 uintptr_t start=planes?(uintptr_t)IOSurfaceGetBaseAddressOfPlane(surface,plane):(uintptr_t)base;
 size_t row=planes?IOSurfaceGetBytesPerRowOfPlane(surface,plane):IOSurfaceGetBytesPerRow(surface);
 size_t computed[4];   // myron: a 'b3a8' surface without plane rows
 if(!row && plane<2 && b3a8Planes(surface,allocation,computed)){start=(uintptr_t)base+computed[plane*2];row=computed[plane*2+1];}
 if(start<(uintptr_t)base || start-(uintptr_t)base>=allocation || !row){refuseSurface(3,surface,d,plane,start-(uintptr_t)base,row);return nil;}
 NBBuffer *buffer=surfaceBuffer(surface,base,bytes);if(!buffer){refuseSurface(4,surface,d,plane,start-(uintptr_t)base,row);return nil;}
 NBTexture *texture=planes?textureOnSurface(buffer,d,surface,planes,plane,start-(uintptr_t)base,row):textureOnBuffer(buffer,d,start-(uintptr_t)base,row,true);
 if(!texture){refuseSurface(5,surface,d,plane,start-(uintptr_t)base,row);return nil;}
 if(gLogTextures)logTexture("iosurface",d,surface,plane,base,start-(uintptr_t)base,row,texture!=nil);
 gSurfaceTextures++;texture.surface=(IOSurfaceRef)CFRetain(surface);[texture countUse];return (id<MTLTexture>)texture;
}
// One L line per library made (its source, size and function names), and with /private/var/ngpu/debug/dump-libraries each library made
// from data written beside the journal (libs/<size>-<hash>.metallib): RenderBox links a function of a library it builds at run time
// (clampedPlusL_v1, which its fragment functions call as custom_blend), and only its bytes say which name its module defines.
static void journalLibrary(NmbLibrary *handle,const char *source,const void *bytes,size_t size) {
 if(gJournalPath.empty())return;
 char head[64];snprintf(head,sizeof head,"L size=%zu src=",size);
 std::string line=std::string(head)+source+" fns=";
 for(uint32_t i=0,n=nmb_library_function_count(handle);i<n && i<64;i++){char name[256]={};nmb_library_function_name(handle,i,name,sizeof name);line+=(i?",":"");line+=name;}
 static const bool dump=access("/private/var/ngpu/debug/dump-libraries",F_OK)==0;
 if(dump && bytes && !strcmp(source,"data")) {
  uint64_t hash=1469598103934665603ull;for(size_t i=0;i<size;i++)hash=(hash^((const uint8_t *)bytes)[i])*1099511628211ull;
  const std::string dir=gJournalPath.substr(0,gJournalPath.rfind('/'))+"/libs";mkdir(dir.c_str(),0755);
  char path[96];snprintf(path,sizeof path,"/%zu-%016llx.metallib",size,(unsigned long long)hash);
  const std::string file=dir+path;
  if(access(file.c_str(),F_OK)!=0)if(FILE *f=fopen(file.c_str(),"w")){fwrite(bytes,1,size,f);fclose(f);line+=" dumped="+file;}
 }
 journal(line);
}
static NSError *nbNoAirSliceError() {
 return [NSError errorWithDomain:MTLLibraryErrorDomain code:MTLLibraryErrorCompileFailure
                 userInfo:@{NSLocalizedDescriptionKey:@"This library does not have a compatible AIR slice for this device"}];
}
static const uint8_t *nbAirSliceBytes(const uint8_t *bytes,size_t size,size_t *loaded,NSError **error) {
 const uint8_t *slice=nullptr;size_t sliceLen=0;std::string diag;
 if(nbFindAirSlice(bytes,size,&slice,&sliceLen,&diag)==NbFatStatus::NoAirSlice) {
  static std::atomic<int> told{0};
  if(told.fetch_add(1)<64)NBLOG(@"native-metal: fat metallib refused (%zu bytes): %s",size,diag.c_str());
  if(error)*error=nbNoAirSliceError();
  *loaded=0;return nullptr;
 }
 *loaded=sliceLen;return slice;
}
- (id<MTLLibrary>)newLibraryWithData:(dispatch_data_t)data error:(NSError **)error {
 const void *bytes=nullptr;size_t size=0;dispatch_data_t mapped=dispatch_data_create_map(data,&bytes,&size);
 size_t loaded=0;NSError *fatError=nil;
 const uint8_t *load=nbAirSliceBytes((const uint8_t *)bytes,size,&loaded,&fatError);
 if(!load && fatError){if(error)*error=fatError;return nil;}
 if(!load){load=(const uint8_t *)bytes;loaded=size;}
 const uint64_t libraryBegan=nowUs();
 NmbLibrary *handle=nmb_library_new(gDevice,load,loaded,false);gTimeLibrary.add(libraryBegan);
 if(!handle)return failWith<id<MTLLibrary>>(error,@"library",nil);
 journalLibrary(handle,"data",load,loaded);
 NBLibrary *library=[NBLibrary new];library.handle=handle;library.storage=mapped;libraryAirBytes(library,load,loaded);
 if(error)*error=nil;return (id<MTLLibrary>)library;
}
// A library file that cannot be read (macOS run36: QuartzCore's default.metallib failed with NSCocoaErrorDomain 260 on a fresh Data
// volume and WindowServer exited): the path, the read's errno and each component's lstat (mode, device, inode) and link target.
static void reportUnreadableLibrary(NSString *path) {
 const char *full=path.fileSystemRepresentation;if(!full)return;
 const int fd=open(full,O_RDONLY);const int openErrno=fd<0?errno:0;if(fd>=0)close(fd);
 std::string walk;std::string prefix;
 for(const char *at=full;*at;) {
  const char *next=strchr(at+1,'/');const std::string part(at,next?next-at:strlen(at));prefix+=part;
  struct stat st={};const int r=lstat(prefix.c_str(),&st);char link[256]={};
  if(r==0 && S_ISLNK(st.st_mode))readlink(prefix.c_str(),link,sizeof link-1);
  char item[400];snprintf(item,sizeof item," [%s %d %o %d/%llu%s%s]",part.c_str(),r==0?0:errno,st.st_mode,st.st_dev,(unsigned long long)st.st_ino,
                          link[0]?" ->":"",link);
  walk+=item;if(!next)break;at=next;
 }
 os_log(OS_LOG_DEFAULT,"NativeAdrenoMetal library unreadable: %{public}s open errno %d:%{public}s",full,openErrno,walk.c_str());
}
- (id<MTLLibrary>)newLibraryWithFile:(NSString *)path error:(NSError **)error {
 NSData *bytes=path?[NSData dataWithContentsOfFile:path options:NSDataReadingMappedIfSafe error:error]:nil;
 if(!bytes){if(path)reportUnreadableLibrary(path);return nil;}
 size_t loaded=0;NSError *fatError=nil;
 const uint8_t *load=nbAirSliceBytes((const uint8_t *)bytes.bytes,bytes.length,&loaded,&fatError);
 if(!load && fatError){if(error)*error=fatError;return nil;}
 if(!load){load=(const uint8_t *)bytes.bytes;loaded=bytes.length;}
 const uint64_t libraryBegan=nowUs();
 NmbLibrary *handle=nmb_library_new(gDevice,load,loaded,false);gTimeLibrary.add(libraryBegan);
 if(!handle)return failWith<id<MTLLibrary>>(error,@"library",nil);
 journalLibrary(handle,(std::string("file:")+path.UTF8String).c_str(),nullptr,loaded);
 NBLibrary *library=[NBLibrary new];library.handle=handle;library.storage=bytes;libraryAirBytes(library,load,loaded);
 if(error)*error=nil;return (id<MTLLibrary>)library;
}
// _MTLDevice's limits (private, iPadOS 27): a pointer to the device's limits struct, whose layout is not published. IconRendering reads
// the 2D texture size limits from it at +0x84 and +0x88 (its only use, by disassembly) and refused every icon texture as too large
// ("Attempting to create too large MTLTexture (max: 0x0)") with the selector unanswered: Settings' and Spotlight's icons were blank.
// Those two words hold the device's 2D size limit (Adreno's 16384); every other word is zero, as the unanswered selector gave.
- (const void *)limits {
 static uint32_t words[1024];static dispatch_once_t once;
 dispatch_once(&once,^{words[0x84/4]=16384;words[0x88/4]=16384;});
 return words;
}
- (BOOL)supportsDynamicLibraries {return YES;}
- (BOOL)supportsRenderDynamicLibraries {return YES;}
- (id<MTLDynamicLibrary>)newDynamicLibraryWithURL:(NSURL *)url error:(NSError **)error {
 if(!url.isFileURL){if(error)*error=nbError(@"a file URL is required");return nil;}
 NmbDynamicLibrary *handle=nmb_dynamic_library_new_with_url(gDevice,url.path.UTF8String);
 if(!handle){NBLOG(@"native-metal: dynamic library %@ refused: %@",url.path,lastError());if(error)*error=nbError(lastError());return nil;}
 if(!gJournalPath.empty())journal("D src=file:"+std::string(url.path.UTF8String?:"?"));
 NBDynamicLibrary *library=[NBDynamicLibrary new];library.handle=handle;if(error)*error=nil;return (id<MTLDynamicLibrary>)library;
}
- (id<MTLDynamicLibrary>)newDynamicLibrary:(id<MTLLibrary>)source error:(NSError **)error {
 if(![(id)source isKindOfClass:[NBLibrary class]]){if(error)*error=nbError(@"foreign library");return nil;}
 NmbDynamicLibrary *handle=nmb_dynamic_library_new(gDevice,[(NBLibrary *)source handle]);
 if(!handle){NBLOG(@"native-metal: dynamic library refused: %@",lastError());if(error)*error=nbError(lastError());return nil;}
 NBDynamicLibrary *library=[NBDynamicLibrary new];library.handle=handle;if(error)*error=nil;return (id<MTLDynamicLibrary>)library;
}
- (id<MTLLibrary>)newLibraryWithURL:(NSURL *)url error:(NSError **)error {
 // Espresso passes scheme-less path URLs ([NSURL URLWithString:@"/System/.../default.metallib"]) where isFileURL is NO.
 if(!url || (!url.isFileURL && (url.scheme.length || url.host.length)) || !url.path.length){if(error)*error=nbError(@"a file URL is required");return nil;}
 return [self newLibraryWithFile:url.path error:error];
}
- (id<MTLLibrary>)newDefaultLibraryWithBundle:(NSBundle *)bundle error:(NSError **)error {
 NSURL *url=[bundle URLForResource:@"default" withExtension:@"metallib"];
 if(!url){if(error)*error=nbError(@"the bundle has no default.metallib");return nil;}
 return [(id<MTLDevice>)self newLibraryWithURL:url error:error];
}
- (id<MTLLibrary>)newDefaultLibrary {return [(id<MTLDevice>)self newDefaultLibraryWithBundle:[NSBundle mainBundle] error:nil];}
- (id<MTLLibrary>)newLibraryWithSource:(NSString *)source options:(MTLCompileOptions *)options error:(NSError **)error {
 if(!source){if(error)*error=nbError(@"no source");return nil;}
 if(options && options.libraryType==MTLLibraryTypeDynamic) {
  if(error)*error=[NSError errorWithDomain:MTLLibraryErrorDomain code:MTLLibraryErrorUnsupported
                                  userInfo:@{NSLocalizedDescriptionKey:@"dynamic libraries are not supported"}];
  return nil;
 }
 NSString *warnings=nil,*failure=nil;
 NSData *metallib=compileMetalSource(source,compileArguments(options),&warnings,&failure);
 if(!metallib) {
  NBLOG(@"native-metal: newLibraryWithSource: %@ | compiler %s",[failure substringToIndex:MIN(failure.length,(NSUInteger)300)],gCompilerLoaded);
  if(error)*error=[NSError errorWithDomain:MTLLibraryErrorDomain code:MTLLibraryErrorCompileFailure userInfo:@{NSLocalizedDescriptionKey:failure}];
  return nil;
 }
 dispatch_data_t data=dispatch_data_create(metallib.bytes,metallib.length,nullptr,^{(void)metallib;});
 id<MTLLibrary> library=[(id<MTLDevice>)self newLibraryWithData:data error:error];
 // A library compiled with warnings comes back without an error, its warnings in the log. The front end here runs in the metal
 // driver's mode, which warns about more than Metal's own compile does (-Wunused-variable among them), and a client may take any
 // error as a failure: WebKit's WebGPU refused every pipeline whose generated MSL left a parameter unused ("Failed to compile the
 // shader source ... warning: unused variable 'parameter0'"), so the WebGPU samples' rotating cube drew nothing.
 if(library && warnings.length) {
  static std::atomic<int> told{0};
  if(told.fetch_add(1)<64)NBLOG(@"native-metal: newLibraryWithSource: compiled with warnings: %@",[warnings substringToIndex:MIN(warnings.length,(NSUInteger)300)]);
 }
 return library;
}
- (void)newLibraryWithSource:(NSString *)source options:(MTLCompileOptions *)options completionHandler:(MTLNewLibraryCompletionHandler)handler {
 dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
  NSError *error=nil;
  id<MTLLibrary> library=[(id<MTLDevice>)self newLibraryWithSource:source options:options error:&error];
  if(handler)handler(library,error);
 });
}
// Function stitching (Core Image via newLibraryWithStitchedDescriptor:, MPSGraph directly via _MTLDevice's
// newLibraryWithDAG:functions:error:) is the front end's request 14, as Metal's own MTLLibraryBuilder writes it: u32 fourcc tags,
// 'dag ' and the DAG text NUL-terminated, 'numf' and the u32 count of functions, then for each function 'bitc', the u32 size and its
// wrapped bitcode (materialized through request 15 first when the function has constant values or a specialized export name). The reply
// is a metallib with the stitched functions. Metal's own path wants its own function objects (their libraryData C++ pointer) and crashes
// on NBFunction.
- (id<MTLLibrary>)newLibraryWithDAG:(NSString *)dag functions:(NSArray<id<MTLFunction>> *)functions error:(NSError **)error {
 if(!dag.length || !functions.count){if(error)*error=nbError(@"a stitched library needs a DAG and functions");return nil;}
 const char *text=dag.UTF8String;
 if(!text || functions.count>UINT32_MAX){if(error)*error=nbError(@"invalid stitching DAG request");return nil;}
 std::vector<uint8_t> request;
 auto word=[&](uint32_t v){const uint8_t *b=(const uint8_t *)&v;request.insert(request.end(),b,b+4);};
 word(0x64616720 /* 'dag ' */);request.insert(request.end(),text,text+strlen(text)+1);
 word(0x6e756d66 /* 'numf' */);word((uint32_t)functions.count);
 for(id function in functions) {
  NSString *why=nil;
  NSData *bitcode=[function isKindOfClass:[NBFunction class]]?stitchedFunctionBitcode((NBFunction *)function,&why):nil;
  if(!bitcode.length || bitcode.length>UINT32_MAX) {
   gStitchFailed++;
   NSString *message=why?:[NSString stringWithFormat:@"stitched function %@ has no bitcode here",[function name]];
   NBLOG(@"native-metal: stitched library: %@",[message substringToIndex:MIN(message.length,(NSUInteger)300)]);
   noteProblem([@"stitched library: " stringByAppendingString:[message substringToIndex:MIN(message.length,(NSUInteger)120)]]);
   if(error)*error=[NSError errorWithDomain:MTLLibraryErrorDomain code:MTLLibraryErrorCompileFailure userInfo:@{NSLocalizedDescriptionKey:message}];
   return nil;
  }
  word(0x62697463 /* 'bitc' */);word((uint32_t)bitcode.length);
  const uint8_t *b=(const uint8_t *)bitcode.bytes;request.insert(request.end(),b,b+bitcode.length);
 }
 // macOS 27's compiler (MTLCompilerObject::stitchFunctionDag) reads three more tagged slots after the functions, each a tag that
 // is consumed whether or not it matches, and aborts when the request ends before them: 'nums' and the count of scripts, 'ptfm'
 // and the platform, 'arid' and the size of an archive id. None of them, as zeros.
 word(0x6e756d73 /* 'nums' */);word(0);word(0x7074666d /* 'ptfm' */);word(0);word(0x61726964 /* 'arid' */);word(0);
 NSString *warnings=nil,*failure=nil;
 NSData *metallib=codeGenRequest(14,request,&warnings,&failure);
 if(!metallib) {
  gStitchFailed++;
  NBLOG(@"native-metal: stitched library: %@",[failure substringToIndex:MIN(failure.length,(NSUInteger)300)]);
  noteProblem([@"stitched library: " stringByAppendingString:[failure substringToIndex:MIN(failure.length,(NSUInteger)120)]]);
  if(error)*error=[NSError errorWithDomain:MTLLibraryErrorDomain code:MTLLibraryErrorCompileFailure userInfo:@{NSLocalizedDescriptionKey:failure}];
  return nil;
 }
 gStitchMade++;
 dispatch_data_t data=dispatch_data_create(metallib.bytes,metallib.length,nullptr,^{(void)metallib;});
 return [(id<MTLDevice>)self newLibraryWithData:data error:error];
}
- (id<MTLLibrary>)newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor *)d error:(NSError **)error {
 NSArray<MTLFunctionStitchingGraph *> *graphs=d.functionGraphs;NSArray<id<MTLFunction>> *functions=d.functions;
 if(!graphs.count || !functions.count){if(error)*error=nbError(@"a stitched library needs graphs and functions");return nil;}
 NSString *dag=[(id<NBOriginalStitching>)self newDagStringWithGraphs:graphs];
 if(!dag.length){if(error)*error=nbError(@"the stitching graphs have no DAG text");return nil;}
 return [self newLibraryWithDAG:dag functions:functions error:error];
}
- (id<MTLLibrary>)newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor *)d destinationBinaryArchive:(id<MTLBinaryArchive>)archive error:(NSError **)error {
 (void)archive;return [(id<MTLDevice>)self newLibraryWithStitchedDescriptor:d error:error];
}
- (void)newLibraryWithStitchedDescriptor:(MTLStitchedLibraryDescriptor *)d completionHandler:(MTLNewLibraryCompletionHandler)handler {
 dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0),^{
  NSError *error=nil;
  id<MTLLibrary> library=[(id<MTLDevice>)self newLibraryWithStitchedDescriptor:d error:&error];
  if(handler)handler(library,error);
 });
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)function error:(NSError **)error {
 return [(id<MTLDevice>)self newComputePipelineStateWithFunction:function options:MTLPipelineOptionNone reflection:nil error:error];
}
// A refused compute pipeline in the unified log (public) and the client's row, the first 64 of a process: Core Image's program creation
// returned null in iconservicesagent with every render pipeline made, and a compute refusal was only ever a row (the client table was full).
static void computeRefused(id<MTLFunction> function,NSString *why) {
 static std::atomic<int> told{0};
 NBFunction *f=[(id)function isKindOfClass:[NBFunction class]]?(NBFunction *)function:nil;
 NSString *text=[NSString stringWithFormat:@"native-metal: compute pipeline refused: %@ k=%s: %@",function.name?:@"?",f?f.constantsText.c_str():"",why];
 if(told.fetch_add(1)<64)NBLOG(@"%@",text);else noteProblem(text);
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithFunction:(id<MTLFunction>)function options:(MTLPipelineOption)options
                                                         reflection:(MTLAutoreleasedComputePipelineReflection *)reflection error:(NSError **)error {
 if(reflection)*reflection=nil;
 if(![(id)function isKindOfClass:[NBFunction class]] || ![(NBFunction *)function handle]) {
  computeRefused(function,[(id)function isKindOfClass:[NBFunction class]]?@"a function with no runtime handle (a Core Image kernel, only stitched)":@"foreign function");
  if(error)*error=nbError(@"foreign function");return nil;
 }
 const NmbPipelineOptions creation={(uint64_t)options,nullptr,0};
 const uint64_t pipelineBegan=nowUs();
 NmbComputePipeline *handle=nmb_compute_pipeline_new_with_options(gDevice,[(NBFunction *)function handle],&creation);
 NBFunction *built=(NBFunction *)function;
 if(!handle)if(NBFunction *rebuilt=zeroRestFunction((NBFunction *)function)) {
  handle=nmb_compute_pipeline_new_with_options(gDevice,rebuilt.handle,&creation);if(handle)built=rebuilt;
 }
 gTimePipeline.add(pipelineBegan);
 if(!handle) {
  computeRefused(function,lastError());
  return failWith<id<MTLComputePipelineState>>(error,@"compute pipeline",nil);
 }
 if(reflection && wantsReflection(options)) {
  NmbComputePipelineDescriptor p={};p.function=built.handle;p.max_call_stack_depth=1;
  *reflection=(MTLComputePipelineReflection *)computeReflection(&p);
 }
 NBComputePipeline *state=[NBComputePipeline new];state.handle=handle;gPipelines++;if(error)*error=nil;return (id<MTLComputePipelineState>)state;
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)d options:(MTLPipelineOption)options
                                                       reflection:(MTLAutoreleasedComputePipelineReflection *)reflection error:(NSError **)error {
 if(reflection)*reflection=nil;
 NmbComputePipelineDescriptor p={};std::vector<NmbFunction *> linked,privateLinked;std::vector<NmbDynamicLibrary *> preloaded;
 if(!computeDescriptor(d,&p,linked,privateLinked,error,&preloaded)){computeRefused(d.computeFunction,error && *error?(*error).localizedDescription:@"descriptor");return nil;}
 std::vector<NmbBinaryArchive *> archives;
 if(!pipelineArchives(d.binaryArchives,archives,error))return nil;
 const NmbPipelineOptions creation={(uint64_t)options,archives.data(),archives.size()};
 const uint64_t pipelineBegan=nowUs();
 NmbComputePipeline *handle=nmb_compute_pipeline_new_with_descriptor(gDevice,&p,&creation);
 // Metal builds a kernel that reads a constant nobody set; the runtime refuses it: once more with those constants zero. The rebuilt
 // function lives to the end of the call, as the reflection below reads its handle: held in the block alone, it went with the block,
 // and the reflection read a released function (cameracaptured's CCPortrait kernels: SIGSEGV at 0 in the precompilation, every boot).
 NBFunction *rebuilt=nil;
 if(!handle) {
  rebuilt=zeroRestFunction((NBFunction *)d.computeFunction);
  if(rebuilt){p.function=rebuilt.handle;handle=nmb_compute_pipeline_new_with_descriptor(gDevice,&p,&creation);}
 }
 gTimePipeline.add(pipelineBegan);
 if(!handle) {
  computeRefused(d.computeFunction,lastError());
  return failWith<id<MTLComputePipelineState>>(error,@"compute pipeline",nil);
 }
 if(reflection && wantsReflection(options))*reflection=(MTLComputePipelineReflection *)computeReflection(&p);
 NBComputePipeline *state=[NBComputePipeline new];state.handle=handle;state.label=d.label;gPipelines++;
 if(error)*error=nil;return (id<MTLComputePipelineState>)state;
}
// iPadOS 27's QuartzCore builds its backdrop compute pipelines (Liquid Glass luma, backdrop capture) with this short form: unanswered, the
// render server got nil and aborted with "Metal failed to build compute pipeline" on the first backdrop (a respring).
- (void)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)d completionHandler:(void (^)(id<MTLComputePipelineState>,NSError *))handler {
 NSError *error=nil;
 id<MTLComputePipelineState> state=[(id<MTLDevice>)self newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionNone reflection:nil error:&error];
 if(handler)handler(state,error);
}
- (id<MTLComputePipelineState>)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)d error:(NSError **)error {
 return [(id<MTLDevice>)self newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionNone reflection:nil error:error];
}
- (void)newComputePipelineStateWithDescriptor:(MTLComputePipelineDescriptor *)d options:(MTLPipelineOption)options
                            completionHandler:(MTLNewComputePipelineStateWithReflectionCompletionHandler)handler {
 NSError *error=nil;MTLComputePipelineReflection *reflection=nil;
 id<MTLComputePipelineState> state=[(id<MTLDevice>)self newComputePipelineStateWithDescriptor:d options:options reflection:&reflection error:&error];
 handler(state,reflection,error);
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)d error:(NSError **)error {
 return [(id<MTLDevice>)self newRenderPipelineStateWithDescriptor:d options:MTLPipelineOptionNone reflection:nil error:error];
}
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)d options:(MTLPipelineOption)options
                                                        reflection:(MTLAutoreleasedRenderPipelineReflection *)reflection error:(NSError **)error {
 if(reflection)*reflection=nil;
 auto *p=new NBRenderDescriptor();
 if(!renderDescriptor(d,p,error)) {
  static std::atomic<int> told{0};
  if(told.fetch_add(1)<64)NBLOG(@"native-metal: render pipeline descriptor refused (vertex %@, fragment %@): %@",d.vertexFunction.name,
                               d.fragmentFunction.name,error?(*error).localizedDescription:@"?");
  delete p;return nil;
 }
 std::vector<NmbBinaryArchive *> archives;
 if(!pipelineArchives(d.binaryArchives,archives,error)){delete p;return nil;}
 const NmbPipelineOptions creation={(uint64_t)options,archives.data(),archives.size()};
 const uint64_t pipelineBegan=nowUs();const NBCost costBegan=NBCost::now();
 uint64_t cacheBefore[10]={};if(!gJournalPath.empty())nmb_device_work_stats(gDevice,cacheBefore);
 NmbRenderPipeline *handle=nmb_render_pipeline_new_with_options(gDevice,p,&creation);
 __attribute__((objc_precise_lifetime)) MTLRenderPipelineDescriptor *retry=nil;
 if(!handle && [lastError() containsString:@"FunctionConstant"]) {
  // As for compute pipelines, preserve explicit constants and supply zero for the remaining reads.
  // Keep the original error for both stages: rebuilding the vertex function changes lastError().
  NSString *why=lastError();
  NBFunction *vertex=zeroRestFunction((NBFunction *)d.vertexFunction,why);
  NBFunction *fragment=zeroRestFunction((NBFunction *)d.fragmentFunction,why);
  if(vertex || fragment) {
   retry=[d copy];
   if(vertex)retry.vertexFunction=(id<MTLFunction>)vertex;
   if(fragment)retry.fragmentFunction=(id<MTLFunction>)fragment;
   auto *rebuilt=new NBRenderDescriptor();
   if(renderDescriptor(retry,rebuilt,error)) {
    delete p;p=rebuilt;
    handle=nmb_render_pipeline_new_with_options(gDevice,p,&creation);
   } else delete rebuilt;
  }
 }
 gTimePipeline.add(pipelineBegan);
 // With diagnostics on: which Metal functions the program Turnip just built for this pipeline belongs to (tu_darwin_last_program gives
 // the vertex and fragment shader hashes of the last program this thread built; the pass records of the frame trace name a pass's
 // heaviest fragment shader by the same hash). One line per fragment hash, at most 512.
 if(handle && diagOn()) {
  static void (*lastProgram)(uint32_t *,uint32_t *)=nullptr;static std::atomic<bool> looked{false};
  if(!looked.load() && !gLoaderPath.empty()) {
   if(void *turnip=dlopen(gLoaderPath.c_str(),RTLD_NOW|RTLD_NOLOAD)){lastProgram=(void (*)(uint32_t *,uint32_t *))dlsym(turnip,"tu_darwin_last_program");looked.store(true);}
  }
  uint32_t vs=0,fs=0;
  if(lastProgram)lastProgram(&vs,&fs);
  if(fs) {
   static std::mutex seenLock;static std::set<uint32_t> seen;
   bool fresh=false;{std::lock_guard<std::mutex> lock(seenLock);fresh=seen.size()<512 && seen.insert(fs).second;}
   if(fresh)os_log(OS_LOG_DEFAULT,"NativeAdrenoMetal shader fs %{public}08x vs %{public}08x | frag %{public}@ vert %{public}@ | %llu us",fs,vs,
                   d.fragmentFunction.name,d.vertexFunction.name,(unsigned long long)(nowUs()-pipelineBegan));
  }
 }
 if(handle && reflection && wantsReflection(options))*reflection=(MTLRenderPipelineReflection *)renderReflection(p);
 delete p;
 std::string cost=gJournalPath.empty()?std::string():NBCost::now().since(costBegan);
 if(!gJournalPath.empty()) {   // what the shader cache did for this making: artifacts found, not found, handed to the directory
  uint64_t after[10]={};nmb_device_work_stats(gDevice,after);
  char text[96];snprintf(text,sizeof text," cache hit=%llu miss=%llu wr=%llu",(unsigned long long)(after[7]-cacheBefore[7]),(unsigned long long)(after[8]-cacheBefore[8]),
   (unsigned long long)(after[9]-cacheBefore[9]));
  cost+=text;
 }
 journalRenderPipeline(d,pipelineBegan,handle?nullptr:nmb_last_error(),cost);
 if(!handle) {
  // The tail of the text (what a client's problem row keeps) names the fragment function, the linked functions given and the compiler's
  // state: a missing linked function there is RenderBox's stitched custom_blend, which needs the compiler.
  // linked: the fragment stage's linked functions, public+private; preloaded: its dynamic libraries, which this file does not pass on.
  // ... and the linked functions' names: a symbol the runtime asks for that none of them is named (RenderBox's custom_blend, given
  // as one private function) says which name the caller's function has instead.
  NSMutableArray<NSString *> *names=[NSMutableArray array];
  for(id<MTLFunction> f in d.fragmentLinkedFunctions.functions)[names addObject:f.name?:@"?"];
  for(id<MTLFunction> f in d.fragmentLinkedFunctions.privateFunctions)[names addObject:[@"private:" stringByAppendingString:f.name?:@"?"]];
  NSString *why=[NSString stringWithFormat:@"%@ | frag %@ linked %lu+%lu (%@) preloaded %lu stitched %u/%u compiler %s",lastError(),d.fragmentFunction.name,
      (unsigned long)d.fragmentLinkedFunctions.functions.count,(unsigned long)d.fragmentLinkedFunctions.privateFunctions.count,
      [names componentsJoinedByString:@","],(unsigned long)d.fragmentPreloadedLibraries.count,gStitchMade.load(),
      gStitchMade.load()+gStitchFailed.load(),gCompilerLoaded];
  static std::atomic<int> told{0};
  if(told.fetch_add(1)<64)NBLOG(@"native-metal: render pipeline refused: %@",why);else noteProblem([@"render pipeline: " stringByAppendingString:why]);
  if(error)*error=nbError([@"render pipeline: " stringByAppendingString:why]);
  return nil;
 }
 NBRenderPipeline *state=[NBRenderPipeline new];state.handle=handle;state.stateFormat=(uint32_t)d.colorAttachments[0].pixelFormat;gPipelines++;if(error)*error=nil;
 if(dumpDescribes())state.dumpInfo=renderDumpInfo(d);
 return (id<MTLRenderPipelineState>)state;
}
// The asynchronous forms make the pipeline on the caller's thread and call the handler before returning, as the library's
// newFunctionWithName:constantValues:completionHandler: does (RenderBox's pipeline loader, Core Image's bilateral solver).
// A tile pipeline (MTLTileRenderPipelineDescriptor): the runtime compiles the tile function as a compute kernel under the descriptor's
// colour formats; a render encoder dispatches it per tile of its pass.
- (id<MTLRenderPipelineState>)newRenderPipelineStateWithTileDescriptor:(MTLTileRenderPipelineDescriptor *)d options:(MTLPipelineOption)options
                                                          reflection:(MTLRenderPipelineReflection **)reflection error:(NSError **)error {
 if(reflection)*reflection=nil;
 NBFunction *tile=[(id)d.tileFunction isKindOfClass:[NBFunction class]]?(NBFunction *)d.tileFunction:nil;
 if(!tile){if(error)*error=nbError(@"tile pipeline: foreign or missing tile function");return nil;}
 NmbTilePipelineDescriptor p={};
 p.tile=tile.handle;
 for(unsigned i=0;i<8;i++)p.formats[i]=d.colorAttachments[i].pixelFormat;
 p.samples=singleSample()?1:d.rasterSampleCount;
 p.threadgroup_matches_tile=d.threadgroupSizeMatchesTileSize;
 p.max_threads=d.maxTotalThreadsPerThreadgroup;
 p.max_call_stack_depth=d.maxCallStackDepth;
 p.adding_binary_functions=d.supportAddingBinaryFunctions;
 for(unsigned i=0;i<31;i++)p.mutability[i]=d.tileBuffers[i].mutability;
 std::vector<NmbFunction *> linkedStore,privateStore;
 MTLLinkedFunctions *linked=d.linkedFunctions;
 if(!linkedHandles(linked.functions,linkedStore) || !linkedHandles(linked.privateFunctions,privateStore)) {
  if(error)*error=nbError(@"tile pipeline: foreign linked function");return nil;
 }
 p.linked=linkedStore.data();p.linked_count=linkedStore.size();p.private_linked=privateStore.data();p.private_linked_count=privateStore.size();
 std::vector<NmbBinaryArchive *> archives;
 if(!pipelineArchives(d.binaryArchives,archives,error))return nil;
 const NmbPipelineOptions creation={(uint64_t)options,archives.data(),archives.size()};
 const uint64_t began=nowUs();
 NmbRenderPipeline *handle=nmb_tile_pipeline_new(gDevice,&p,&creation);gTimePipeline.add(began);
 if(!handle) {
  NSString *why=[NSString stringWithFormat:@"%@ | tile %@",lastError(),tile.name];
  static std::atomic<int> told{0};
  if(told.fetch_add(1)<64)NBLOG(@"native-metal: tile pipeline refused: %@",why);else noteProblem([@"tile pipeline: " stringByAppendingString:why]);
  if(error)*error=nbError([@"tile pipeline: " stringByAppendingString:why]);
  return nil;
 }
 NBRenderPipeline *state=[NBRenderPipeline new];state.handle=handle;state.stateFormat=(uint32_t)d.colorAttachments[0].pixelFormat;
 gPipelines++;gTilePipelines++;if(error)*error=nil;
 return (id<MTLRenderPipelineState>)state;
}
- (void)newRenderPipelineStateWithTileDescriptor:(MTLTileRenderPipelineDescriptor *)d options:(MTLPipelineOption)options
                               completionHandler:(MTLNewRenderPipelineStateWithReflectionCompletionHandler)handler {
 NSError *error=nil;MTLRenderPipelineReflection *reflection=nil;
 id<MTLRenderPipelineState> state=[(id<MTLDevice>)self newRenderPipelineStateWithTileDescriptor:d options:options reflection:&reflection error:&error];
 handler(state,reflection,error);
}
- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)d completionHandler:(MTLNewRenderPipelineStateCompletionHandler)handler {
 NSError *error=nil;id<MTLRenderPipelineState> state=[(id<MTLDevice>)self newRenderPipelineStateWithDescriptor:d error:&error];
 handler(state,error);
}
- (void)newRenderPipelineStateWithDescriptor:(MTLRenderPipelineDescriptor *)d options:(MTLPipelineOption)options
                           completionHandler:(MTLNewRenderPipelineStateWithReflectionCompletionHandler)handler {
 NSError *error=nil;MTLRenderPipelineReflection *reflection=nil;
 id<MTLRenderPipelineState> state=[(id<MTLDevice>)self newRenderPipelineStateWithDescriptor:d options:options reflection:&reflection error:&error];
 handler(state,reflection,error);
}
- (void)newComputePipelineStateWithFunction:(id<MTLFunction>)function completionHandler:(MTLNewComputePipelineStateCompletionHandler)handler {
 NSError *error=nil;id<MTLComputePipelineState> state=[(id<MTLDevice>)self newComputePipelineStateWithFunction:function error:&error];
 handler(state,error);
}
- (void)newComputePipelineStateWithFunction:(id<MTLFunction>)function options:(MTLPipelineOption)options
                          completionHandler:(MTLNewComputePipelineStateWithReflectionCompletionHandler)handler {
 NSError *error=nil;MTLComputePipelineReflection *reflection=nil;
 id<MTLComputePipelineState> state=[(id<MTLDevice>)self newComputePipelineStateWithFunction:function options:options reflection:&reflection error:&error];
 handler(state,reflection,error);
}
// SPI: a precompiled pipeline library (RenderBox.framework/default.pipelinelib) holds Apple GPU binaries. None is opened; the caller logs the
// error and builds its pipelines from the shader library instead (RB::Device::render_pipeline_state).
- (id)newPipelineLibraryWithFilePath:(NSString *)path error:(NSError **)error {
 if(error)*error=nbError([NSString stringWithFormat:@"no pipeline library on this GPU: %@",path.lastPathComponent]);
 return nil;
}
- (id<MTLBinaryArchive>)newBinaryArchiveWithDescriptor:(MTLBinaryArchiveDescriptor *)d error:(NSError **)error {
 if(d.url && !d.url.isFileURL){if(error)*error=nbError(@"a file URL is required");return nil;}
 NmbBinaryArchive *handle=nmb_binary_archive_new(gDevice,d.url?d.url.fileSystemRepresentation:nullptr);
 if(!handle)return failWith<id<MTLBinaryArchive>>(error,@"binary archive",nil);
 NBBinaryArchive *archive=[NBBinaryArchive new];archive.handle=handle;if(error)*error=nil;return (id<MTLBinaryArchive>)archive;
}
- (NSUInteger)requiredLinearTextureBytesPerRowForDescriptor:(MTLTextureDescriptor *)d {
 const uint64_t row=nmb_device_linear_bytes_per_row(gDevice,d.pixelFormat,d.width);
 if(!row)NBLOG(@"native-metal: requiredLinearTextureBytesPerRow: %@",lastError());
 return row;
}
// An MTLIndirectCommandBufferDescriptor property a target's header may not declare (the inherited render states are newer than its
// SDK), or its default where the descriptor has none.
static uint64_t icbCount(id d,const char *name,uint64_t fallback) {
 SEL selector=sel_registerName(name);
 return [d respondsToSelector:selector]?((NSUInteger (*)(id,SEL))objc_msgSend)(d,selector):fallback;
}
static uint64_t icbFlag(id d,const char *name,bool fallback) {
 SEL selector=sel_registerName(name);
 return [d respondsToSelector:selector]?((BOOL (*)(id,SEL))objc_msgSend)(d,selector)!=NO:fallback;
}
- (id<MTLIndirectCommandBuffer>)newIndirectCommandBufferWithDescriptor:(MTLIndirectCommandBufferDescriptor *)d maxCommandCount:(NSUInteger)count
                                                               options:(MTLResourceOptions)options {
 if(!d)return nil;
 const NmbIndirectCommandBufferDescriptor r={(uint64_t)d.commandTypes,(uint64_t)d.inheritPipelineState,(uint64_t)d.inheritBuffers,
     (uint64_t)d.maxVertexBufferBindCount,(uint64_t)d.maxFragmentBufferBindCount,(uint64_t)d.maxKernelBufferBindCount,
     icbCount(d,"maxKernelThreadgroupMemoryBindCount",UINT64_MAX),icbFlag(d,"supportDynamicAttributeStride",false),
     icbFlag(d,"inheritDepthStencilState",true),icbFlag(d,"inheritDepthBias",true),icbFlag(d,"inheritDepthClipMode",true),
     icbFlag(d,"inheritCullMode",true),icbFlag(d,"inheritFrontFacingWinding",true),icbFlag(d,"inheritTriangleFillMode",true)};
 NmbIndirectCommandBuffer *handle=nmb_icb_new(gDevice,&r,count,(uint64_t)options);
 if(!handle) {
  NBLOG(@"native-metal: indirect command buffer (types %#lx, %lu commands) refused: %@",(unsigned long)d.commandTypes,(unsigned long)count,lastError());
  return nil;
 }
 NBIndirectCommandBuffer *icb=[NBIndirectCommandBuffer new];icb.handle=handle;icb.options=options;return (id<MTLIndirectCommandBuffer>)icb;
}
- (id<MTLArgumentEncoder>)newArgumentEncoderWithArguments:(NSArray<MTLArgumentDescriptor *> *)arguments {
 std::vector<NmbArgumentDescriptor> raw;raw.reserve(arguments.count);
 for(MTLArgumentDescriptor *a in arguments)
  raw.push_back({(uint32_t)a.dataType,(uint32_t)a.index,(uint32_t)a.arrayLength,(uint32_t)a.access,(uint32_t)a.textureType,(uint32_t)a.constantBlockAlignment});
 return argumentEncoder(nmb_argument_encoder_new(gDevice,raw.data(),raw.size()),"newArgumentEncoderWithArguments");
}
- (id<MTLArgumentEncoder>)newArgumentEncoderWithBufferBinding:(id<MTLBufferBinding>)binding {
 if(![(id)binding isKindOfClass:[NBBufferArgument class]]) {
  NBLOG(@"native-metal: newArgumentEncoderWithBufferBinding: a foreign binding");return nil;
 }
 return argumentEncoder(nmb_buffer_binding_argument_encoder(gDevice,[(NBBufferArgument *)binding binding]),"newArgumentEncoderWithBufferBinding");
}
- (id)newIndirectArgumentBufferLayoutWithStructType:(MTLStructType *)structType {
 std::deque<std::vector<NmbStructMember>> arena;const NmbStructMember *members=nullptr;size_t count=0;
 if(!collectIndirectStructMembers(structType,0,nmb_argument_layout_max_nesting(),arena,&members,&count)) {
  if(structType)NBLOG(@"native-metal: newIndirectArgumentBufferLayoutWithStructType: refused: invalid or over-nested struct");
  return nil;
 }
 NmbArgumentLayout *handle=nmb_argument_layout_new(members,count);
 if(!handle){NBLOG(@"native-metal: newIndirectArgumentBufferLayoutWithStructType: refused: %@",lastError());return nil;}
 return makeIndirectArgumentBufferLayout(self,handle,structType);
}
- (id<MTLArgumentEncoder>)newArgumentEncoderWithLayout:(id)layout {
 NBIndirectArgumentLayoutHolder *holder=iabHolderOf(layout);
 if(!holder || !holder.handle){NBLOG(@"native-metal: newArgumentEncoderWithLayout: a foreign layout");return nil;}
 id<MTLArgumentEncoder> enc=argumentEncoder(nmb_layout_argument_encoder(gDevice,holder.handle),"newArgumentEncoderWithLayout");
 if(enc)[(NBArgumentEncoder *)enc setLayout:layout];
 return enc;
}
- (id<MTLArgumentEncoder>)newIndirectArgumentEncoderWithLayout:(id)layout {return [self newArgumentEncoderWithLayout:layout];}
- (id<MTLArgumentEncoder>)newIndirectArgumentEncoderWithArguments:(NSArray<MTLArgumentDescriptor *> *)arguments {return [self newArgumentEncoderWithArguments:arguments];}
- (id<MTLSamplerState>)newSamplerStateWithDescriptor:(MTLSamplerDescriptor *)d {
 NmbSamplerDescriptor s={(uint64_t)d.minFilter,(uint64_t)d.magFilter,(uint64_t)d.mipFilter,(uint64_t)d.sAddressMode,(uint64_t)d.tAddressMode,(uint64_t)d.rAddressMode,
     (uint64_t)d.borderColor,(uint64_t)d.normalizedCoordinates,d.maxAnisotropy,(uint64_t)d.compareFunction,(uint64_t)d.lodAverage,d.lodMinClamp,d.lodMaxClamp};
 NmbSampler *handle=nmb_sampler_new(gDevice,&s);
 if(!handle){NBLOG(@"native-metal: sampler refused: %@",lastError());return nil;}
 NBSampler *sampler=[NBSampler new];sampler.handle=handle;sampler.descriptor=s;return (id<MTLSamplerState>)sampler;
}
- (id<MTLDepthStencilState>)newDepthStencilStateWithDescriptor:(MTLDepthStencilDescriptor *)d {
 auto face=[](MTLStencilDescriptor *s)->NmbStencil {
  return {(uint64_t)s.stencilCompareFunction,(uint64_t)s.stencilFailureOperation,(uint64_t)s.depthFailureOperation,(uint64_t)s.depthStencilPassOperation,s.readMask,s.writeMask};
 };
 NmbDepthStencilDescriptor s={(uint64_t)d.depthCompareFunction,(uint64_t)d.depthWriteEnabled,face(d.frontFaceStencil),face(d.backFaceStencil)};
 NmbDepthStencil *handle=nmb_depth_stencil_new(gDevice,&s);
 if(!handle){NBLOG(@"native-metal: depth/stencil state refused: %@",lastError());return nil;}
 NBDepthStencil *state=[NBDepthStencil new];state.handle=handle;
 if(dumpDescribes())state.dumpInfo=[NSString stringWithFormat:@"compare %lu write %d%@",(unsigned long)d.depthCompareFunction,d.depthWriteEnabled,
                                      d.frontFaceStencil.stencilCompareFunction!=MTLCompareFunctionAlways || d.frontFaceStencil.depthStencilPassOperation?@" stencil":@""];
 return (id<MTLDepthStencilState>)state;
}
@end

// The runtime's device answers as methods of the device class. Each is a fixed property of the device, so one with an argument is asked once
// per argument and kept: QuartzCore asks thousands a second while the screen moves.
static std::unordered_map<SEL,uint64_t> gAnswers;
static NSUInteger countAnswer(id,SEL cmd) {return (NSUInteger)gAnswers.at(cmd);}
static BOOL flagAnswer(id,SEL cmd) {return gAnswers.at(cmd)!=0;}
static uint64_t askAnswer(SEL cmd,NSUInteger arg) {
 static std::mutex lock;
 static std::unordered_map<SEL,std::unordered_map<NSUInteger,uint64_t>> kept;
 {std::lock_guard<std::mutex> hold(lock);
  auto answers=kept.find(cmd);
  if(answers!=kept.end()){auto answer=answers->second.find(arg);if(answer!=answers->second.end())return answer->second;}}
 uint64_t value=0;
 if(!nmb_device_answer(gDevice,sel_getName(cmd),arg,&value)){NBLOG(@"native-metal: %s(%lu): %@",sel_getName(cmd),(unsigned long)arg,lastError());value=0;}
 std::lock_guard<std::mutex> hold(lock);
 kept[cmd][arg]=value;
 return value;
}
static NSUInteger countArgAnswer(id,SEL cmd,NSUInteger arg) {return (NSUInteger)askAnswer(cmd,arg);}
static BOOL flagArgAnswer(id,SEL cmd,NSUInteger arg) {return askAnswer(cmd,arg)!=0;}
static BOOL signedFlagArgAnswer(id,SEL cmd,NSInteger arg) {return askAnswer(cmd,(NSUInteger)arg)!=0;}
// droidvmFamilyBlockers: the rows of Apple's tables that keep a family from being claimed here, with their states (gfxprobe families).
static NSString *familyBlockers(id,SEL,NSInteger family) {
 std::string text(nmb_device_family_blockers(gDevice,family,nullptr,0)+1,'\0');
 nmb_device_family_blockers(gDevice,family,text.data(),text.size());
 return [NSString stringWithUTF8String:text.c_str()];
}
// _MTLDevice's getters read a limits structure inside the device, and IconRendering reads the 2D texture bounds from it directly (0 x 0 makes
// every icon texture too large). Each field a base getter reads gets this device's answer; the field is found by writing a marker and calling
// the getter, so no OS's layout is assumed.
static void fillBaseLimits(id device) {
 Class base=objc_getClass("_MTLDevice");
 SEL limitsSel=sel_registerName("limits");
 if(!base || !device || ![device isKindOfClass:base] || !class_getInstanceMethod(base,limitsSel))return;
 uint8_t *limits=((uint8_t *(*)(id,SEL))objc_msgSend)(device,limitsSel);
 const ptrdiff_t at=limits-(uint8_t *)(__bridge void *)device;
 const ptrdiff_t instance=(ptrdiff_t)class_getInstanceSize(base);
 if(!limits || at<=0 || at>=instance)return;
 // The structure ends where the next instance variable of the base class begins.
 ptrdiff_t end=instance;bool found=false;
 unsigned count=0;Ivar *ivars=class_copyIvarList(base,&count);
 for(unsigned i=0;i<count;i++) {
  const ptrdiff_t offset=ivar_getOffset(ivars[i]);
  if(offset==at)found=true;
  else if(offset>at && offset<end)end=offset;
 }
 free(ivars);
 if(!found || end-at<8)return;
 const size_t size=(size_t)(end-at);
 unsigned filled=0;
 for(const auto &answer:gAnswers) {
  const char *name=sel_getName(answer.first);
  if(strncmp(name,"max",3) && strncmp(name,"min",3))continue;
  Method own=class_getInstanceMethod(object_getClass(device),answer.first),original=class_getInstanceMethod(base,answer.first);
  if(!own || !original || method_getTypeEncoding(own)[0]!='Q' || method_getNumberOfArguments(original)!=2)continue;
  NSUInteger (*getter)(id,SEL)=(NSUInteger (*)(id,SEL))method_getImplementation(original);
  for(size_t offset=0;offset+4<=size;offset+=4) {
   uint32_t saved;memcpy(&saved,limits+offset,4);
   const uint32_t marker=0x5a17c000u|(uint32_t)(offset&0xfff);
   memcpy(limits+offset,&marker,4);
   const NSUInteger seen=getter(device,answer.first);
   memcpy(limits+offset,&saved,4);
   if((uint32_t)seen!=marker || (seen>>32)!=0)continue;
   // A 64-bit field also reads the next four bytes.
   bool wide=false;
   if(offset+8<=size) {
    uint32_t next,one=1;memcpy(&next,limits+offset+4,4);
    memcpy(limits+offset,&marker,4);memcpy(limits+offset+4,&one,4);
    wide=(getter(device,answer.first)>>32)==1;
    memcpy(limits+offset,&saved,4);memcpy(limits+offset+4,&next,4);
   }
   const uint64_t value=answer.second;
   if(wide)memcpy(limits+offset,&value,8);
   else {const uint32_t narrow=value>UINT32_MAX?UINT32_MAX:(uint32_t)value;memcpy(limits+offset,&narrow,4);}
   ++filled;
   break;
  }
 }
 // A log line, not a problem: as a problem it stood in every client's one problem row in place of the client's own refusal.
 GLOG(@"native-metal: base limits: %u fields of %zu bytes filled from the device's answers",filled,size);
}
static void installAnswers(Class cls) {
 class_addMethod(cls,sel_registerName("droidvmFamilyBlockers:"),(IMP)familyBlockers,"@24@0:8q16");
 uint32_t kind=0;
 for(size_t i=0;const char *name=nmb_device_answer_selector(i,&kind);i++) {
  SEL sel=sel_registerName(name);uint64_t value=0;
  switch(kind) {
  case NMB_ANSWER_COUNT: case NMB_ANSWER_FLAG:
   // Not a problem row: nothing a process draws depends on these.
   if(!nmb_device_answer(gDevice,name,0,&value)){
    if(class_getInstanceMethod(cls,sel))continue;
    NSString *nbText=[NSString stringWithFormat:@"native-metal: no device answer: %@",lastError()];
    os_log(OS_LOG_DEFAULT,"%{public}s",nbText.UTF8String?:"?");noteProblem(nbText);continue;
   }
   // The scanout shows 8-bit BGRX only, so the compositor must not pick an XR10 framebuffer; other processes' XR10 layers it composites.
   if(!strcmp(name,"supportsExtendedXR10Formats") && (kMacOS ? !strcmp(getprogname(),"WindowServer") :
      (!strstr(getprogname(),"Poster") || !strcmp(getprogname(),"PosterBoard"))))value=0;
   gAnswers[sel]=value;
   class_addMethod(cls,sel,kind==NMB_ANSWER_COUNT?(IMP)countAnswer:(IMP)flagAnswer,kind==NMB_ANSWER_COUNT?"Q16@0:8":"B16@0:8");
   break;
  case NMB_ANSWER_COUNT_ARG: class_addMethod(cls,sel,(IMP)countArgAnswer,"Q24@0:8Q16");break;
  case NMB_ANSWER_FLAG_ARG: class_addMethod(cls,sel,(IMP)flagArgAnswer,"B24@0:8Q16");break;
  case NMB_ANSWER_FLAG_SIGNED_ARG: class_addMethod(cls,sel,(IMP)signedFlagArgAnswer,"B24@0:8q16");break;
  }
 }
}

// With metal-flow= set (NATIVE_METAL_FLOW), the warm pass and work placement counts go to os_log every ten seconds when they changed.
static void logFlowCounts() {
 const char *setting=getenv("NATIVE_METAL_FLOW");
 if(!setting)return;
 const int on=strcmp(setting,"0")!=0;
 static dispatch_source_t timer;
 timer=dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER,0,0,dispatch_get_global_queue(QOS_CLASS_UTILITY,0));
 dispatch_source_set_timer(timer,dispatch_time(DISPATCH_TIME_NOW,10*NSEC_PER_SEC),10*NSEC_PER_SEC,2*NSEC_PER_SEC);
 dispatch_source_set_event_handler(timer,^{
  static uint64_t last[8];
  uint64_t c[8]={};
  if(!nmb_device_flow_counts(gDevice,c) || !memcmp(c,last,sizeof c))return;
  memcpy(last,c,sizeof c);
  os_log(OS_LOG_DEFAULT,"FL flow=%d w %llu/%llu/%llu %lluK cm %llu/%llu lw %llu le %llu",on,(unsigned long long)c[0],(unsigned long long)c[1],
   (unsigned long long)c[2],(unsigned long long)(c[3]>>10),(unsigned long long)c[4],(unsigned long long)c[5],(unsigned long long)c[6],(unsigned long long)c[7]);
 });
 dispatch_resume(timer);
}

// With diag=1, a process other than the render server (which has the telemetry table) writes what it compiled to the system log
// every 30 s while that changes: pipeline states, libraries and compiler requests made with their total and longest times, the
// driver pipelines made (in all, at a state's creation, at a draw or dispatch) and the driver's time in them, the shader cache's
// hits, misses and writes, and the MiB of the runtime's pooled, kept and dedicated blocks. One line a process, so a boot's log
// says which app compiled how much at first use.
static void logClientWork() {
 if(!diagOn() || isRenderServer())return;
 static dispatch_source_t timer;
 timer=dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER,0,0,dispatch_get_global_queue(QOS_CLASS_UTILITY,0));
 dispatch_source_set_timer(timer,dispatch_time(DISPATCH_TIME_NOW,30*NSEC_PER_SEC),30*NSEC_PER_SEC,5*NSEC_PER_SEC);
 dispatch_source_set_event_handler(timer,^{
  static uint64_t last[3];
  uint64_t vp[8]={},work[10]={},mc[10]={},sy[4]={};
  if(!nmb_device_pipeline_counts(gDevice,vp))return;
  (void)nmb_system_cache_counts(sy);
  const uint64_t now[3]={gTimePipeline.count.load(),gTimeCompile.count.load()+gCompileCached.load(),vp[0]};
  if(!memcmp(now,last,sizeof now))return;
  memcpy(last,now,sizeof now);
  (void)nmb_device_work_stats(gDevice,work);(void)nmb_device_memory_counts(gDevice,mc);
  os_log(OS_LOG_DEFAULT,"NativeAdrenoMetal work: pipeline %llu/%llums/%llums library %llu/%llums compile %llu/%llums cached %llu | vk %llu "
   "create %llu/%llu step %llu drv %llu+%llums | cache hit %llu miss %llu wr %llu | system %llu/%lluK rej %llu refused %llu replies %llu | "
   "mem %llu/%llu/%lluM | problems %llu",
   (unsigned long long)gTimePipeline.count.load(),(unsigned long long)(gTimePipeline.total.load()/1000),
   (unsigned long long)(gTimePipeline.slowest.load()/1000),(unsigned long long)gTimeLibrary.count.load(),
   (unsigned long long)(gTimeLibrary.total.load()/1000),(unsigned long long)gTimeCompile.count.load(),
   (unsigned long long)(gTimeCompile.total.load()/1000),(unsigned long long)gCompileCached.load(),(unsigned long long)vp[0],
   (unsigned long long)vp[1],(unsigned long long)vp[2],(unsigned long long)vp[3],(unsigned long long)(vp[4]/1000000),
   (unsigned long long)(vp[5]/1000000),(unsigned long long)work[7],(unsigned long long)work[8],(unsigned long long)work[9],
   (unsigned long long)sy[0],(unsigned long long)(sy[3]>>10),(unsigned long long)sy[1],(unsigned long long)sy[2],
   (unsigned long long)gCompileSystem.load(),
   (unsigned long long)(mc[0]>>20),(unsigned long long)(mc[2]>>20),(unsigned long long)(mc[3]>>20),(unsigned long long)gProblems.load());
 });
 dispatch_resume(timer);
}

// With diag=1, a process other than the render server also writes where its GPU memory is each time the runtime's blocks pass the
// next power of two from 64 MiB up: a process the kernel ends within seconds of its start (iconservicesagent, which reached
// 450 to 700 MiB of blocks in 2 to 6 s) never reaches the 30 s line above. The line separates what only this stack keeps from what
// the process holds: the bytes of the pooled blocks against the bytes placed in them (the rest is room the pools keep and
// fragmentation), the kept empty blocks, the dedicated blocks and the imports; then what the process declared discardable
// (setPurgeableState:, notePurgeable): requests on buffers, textures and heaps, the bytes volatile and empty now, ever made so,
// made non-volatile again, and the largest such object; then what was done with it (nmb_device_purge_counts): the bytes discarded
// now, discarded at memory pressure and by age so far, placed again by a NonVolatile request and by another use, and those never
// discardable because a CPU pointer or GPU address was handed out. RenderBox keeps its recycled buffers, textures and heaps volatile. At most one line per doubling: a
// 250 ms check that writes nothing else.
static void logClientMemory() {
 if(!diagOn() || isRenderServer())return;
 static dispatch_source_t timer;
 timer=dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER,0,0,dispatch_get_global_queue(QOS_CLASS_UTILITY,0));
 dispatch_source_set_timer(timer,dispatch_time(DISPATCH_TIME_NOW,250*NSEC_PER_MSEC),250*NSEC_PER_MSEC,100*NSEC_PER_MSEC);
 dispatch_source_set_event_handler(timer,^{
  static uint64_t next=64ull<<20;
  uint64_t mc[10]={},pg[16]={};
  if(!nmb_device_memory_counts(gDevice,mc))return;
  const uint64_t blocks=mc[0]+mc[2]+mc[3];
  if(blocks<next)return;
  while(next<=blocks)next<<=1;
  (void)nmb_device_purge_counts(gDevice,pg);
  os_log(OS_LOG_DEFAULT,"NativeAdrenoMetal memory: pooled %lluM placed %lluM empty %lluM dedicated %lluM imported %lluM blocks %llu+%llu | "
   "purgeable req %llu/%llu/%llu volatile %lluM empty %lluM ever %lluM back %lluM largest %lluK | "
   "discarded %lluM pressure %lluM age %lluM again %lluM use %lluM pinned %lluM",
   (unsigned long long)(mc[0]>>20),(unsigned long long)(mc[1]>>20),(unsigned long long)(mc[2]>>20),(unsigned long long)(mc[3]>>20),
   (unsigned long long)(mc[4]>>20),(unsigned long long)mc[6],(unsigned long long)mc[7],
   (unsigned long long)gPurgeable[0].load(),(unsigned long long)gPurgeable[1].load(),(unsigned long long)gPurgeable[2].load(),
   (unsigned long long)(gPurgeable[3].load()>>20),(unsigned long long)(gPurgeable[4].load()>>20),
   (unsigned long long)(gPurgeable[5].load()>>20),(unsigned long long)(gPurgeable[6].load()>>20),
   (unsigned long long)(gPurgeable[7].load()>>10),
   (unsigned long long)(pg[9]>>20),(unsigned long long)(pg[1]>>20),(unsigned long long)(pg[3]>>20),
   (unsigned long long)(pg[5]>>20),(unsigned long long)(pg[7]>>20),(unsigned long long)(pg[11]>>20));
 });
 dispatch_resume(timer);
}

static void renderWorkerStart() {
 // The display and encoder wait on these workers. A default-priority submit,
 // completion or allocator worker can otherwise sit runnable behind app work.
 (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE,0);
 renderWorkers().add();
}
extern "C" bool native_bridge_metal_system_cache(const char *reader,const uint32_t *owners,unsigned count,bool writer) {
 if(gDeviceObject)return false;
 nmb_cache_readable_by_all(writer);
 gSystemCacheState=writer?2:0;gSystemCacheText=writer?"filled here":"";
 if(writer || !reader){(void)nmb_system_cache_open(nullptr,nullptr,0);return writer;}
 if(nmb_system_cache_open(reader,owners,count)){gSystemCacheState=1;gSystemCacheText=reader;return true;}
 gSystemCacheState=3;gSystemCacheText=nmb_last_error();
 return false;
}
static void applyTurnipShaderDiskCache(const char *loader,const std::string &root) {
 if(!loader || !*loader)return;
 static std::mutex lock;
 static void *turnipHandle=nullptr;
 static std::string turnipPath;
 void *handle=nullptr;
 {
  std::lock_guard<std::mutex> guard(lock);
  if(!turnipHandle || turnipPath!=loader) {
   void *opened=dlopen(loader,RTLD_LAZY|RTLD_LOCAL);
   if(!opened){NBLOG(@"native-metal: cannot load Turnip %s for shader cache: %s",loader,dlerror()?:"?");return;}
   turnipHandle=opened;
   turnipPath=loader;
  }
  handle=turnipHandle;
 }
 auto setCache=(void (*)(const char *,bool))dlsym(handle,"tu_darwin_set_shader_cache");
 if(!setCache){NBLOG(@"native-metal: Turnip %s lacks tu_darwin_set_shader_cache",loader);return;}
 const std::string ir3=resolveShaderDiskCacheDir(root);
 setCache(ir3.empty()?nullptr:ir3.c_str(),ir3.empty());
}
extern "C" id native_bridge_metal_open(const char *loader,const char *cache,uint64_t registryID,void (*missing)(const char *,const char *)) {
 if(gDeviceObject)return gDeviceObject;
 gMissing=missing;gInFlight=[NSMutableSet set];
 nmb_set_panic_note([](const char *what){NBLOG(@"native-metal: %s",what);});
 applyTurnipShaderDiskCache(loader,cache ? cache : "");
 if(cache && *cache)gCacheRoot=cache;
 const bool renderStderr=diagOn() && nativeIsRenderServer();
 if(diagOn() && !gCacheRoot.empty() && (renderStderr || (getenv("NATIVE_METAL_DUMP_CB") && !strcmp(getprogname(),"iconservicesagent")))) {
  const std::string path=gCacheRoot+"/runtime-stderr.log";
  const int fd=open(path.c_str(),O_WRONLY|O_CREAT|(renderStderr?O_APPEND:O_TRUNC)|O_CLOEXEC|O_NOFOLLOW,0600);
  if(fd>=0) {
   dprintf(fd,"native-metal runtime stderr boot=%s pid=%d\n",getenv("NATIVE_METAL_BOOT_SESSION")?:"unknown",getpid());
   if(fd!=STDERR_FILENO){dup2(fd,STDERR_FILENO);close(fd);}
  }
 }
 const char *cachePath=cache ? cache : "";
 gDevice=isRenderServer()?nmb_device_open_with_worker_start(loader,cachePath,renderWorkerStart):nmb_device_open(loader,cachePath);
 if(loader)gLoaderPath=loader;
 if(diagOn() && loader) {
  if(gpuTraceOn())if(void *library=dlopen(loader,RTLD_NOW|RTLD_NOLOAD))
   gFrameTransport=(bool (*)(uint32_t,const void *,uint32_t))dlsym(library,"tu_darwin_frame_diagnostic");
  nmb_gpu_diagnostic_hook(frameRuntime);
 }
 if(!gDevice){NBLOG(@"native-metal: device refused: %s",nmb_last_error());return nil;}
 watchImportPressure();watchIdleMemory();
 logFlowCounts();
 logClientWork();
 logClientMemory();
 // Where this process's pipeline cache is and whose it is: a cache serves the processes of its user that may write its directory.
 // Then the system layer: read from its directory, filled by this process, refused with the level and why, or not named.
 if(diagOn() || logGpuOn()) {
  static const char *const kStates[]={"none","read","filled","refused"};
  os_log(OS_LOG_DEFAULT,"NativeAdrenoMetal cache: %{public}s uid %d system %{public}s %{public}s",cache?cache:"none",(int)getuid(),
   kStates[gSystemCacheState],gSystemCacheText.c_str());
 }
 if(cache && logGpuOn()) {
  // The render server's journal lies beside its frame trace where that directory exists (macOS: the test run reads it back from there).
  std::string directory=cache;
  if(nativeIsRenderServer() && (mkdir("/private/var/tmp/NativeAdrenoMetal.trace",0755)==0 || errno==EEXIST) &&
     access("/private/var/tmp/NativeAdrenoMetal.trace",W_OK)==0)directory="/private/var/tmp/NativeAdrenoMetal.trace";
  gJournalPath=directory+"/pipelines-"+std::to_string(getpid())+".log";gJournalBegan=nowUs();
  if(directory!=cache)unlink(gJournalPath.c_str());   // one boot's journal: the render server has the same pid at every boot
 }
 char name[128]={};nmb_device_name(gDevice,name,sizeof name);gName=[NSString stringWithUTF8String:name];gRegistryID=registryID;
 // The target families supportsFamily: answers true, with the rows of Apple's tables the device does not meet in them (nmb_device_family_waivers).
 {char waived[4096]={};nmb_device_family_waivers(gDevice,waived,sizeof waived);
  for(char *line=waived,*next;*line;line=next){next=strchr(line,'\n');if(next)*next++=0;else next=line+strlen(line);journal(std::string("F ")+line);}}
 Class base=objc_getClass("_MTLDevice");
#if !TARGET_OS_IPHONE
 // Host instrument: on NSObject every selector a client sends that this file lacks reaches the missing hook, instead of the host's
 // own _MTLDevice implementation.
 if(getenv("NMB_DEVICE_BASE_NSOBJECT"))base=[NSObject class];
#endif
#if TARGET_OS_IPHONE
 // The target's base class ABI (iPadOS 17.7.11, 536 bytes): the dynamic subclass adds no instance variables and reads none of the base's,
 // so only 17's size is held to; the arm64e build (iPadOS 27, whose _MTLDevice is larger) needs the class to exist.
#if defined(__arm64e__)
 if(!base){NBLOG(@"native-metal: no _MTLDevice");return nil;}
#else
 if(!base || class_getInstanceSize(base)!=536){NBLOG(@"native-metal: unexpected _MTLDevice ABI");return nil;}
#endif
#endif
 if(!base)base=[NSObject class];
 Class cls=objc_allocateClassPair(base,"NativeBridgeMetalDevice",0);if(!cls)return nil;
 unsigned count=0;Method *methods=class_copyMethodList([NBDeviceMethods class],&count);
 for(unsigned i=0;i<count;i++)class_addMethod(cls,method_getName(methods[i]),method_getImplementation(methods[i]),method_getTypeEncoding(methods[i]));
 free(methods);installAnswers(cls);class_addProtocol(cls,@protocol(MTLDevice));
 // The original registration (_MTLAddDevice) asserts that a plugin's device conforms to Metal's private device protocol as well; the target's own
 // drivers get it from their IOGPU base class. Conformance only answers conformsToProtocol:, the methods are still looked up one by one.
 if(Protocol *spi=objc_getProtocol("MTLDeviceSPI"))class_addProtocol(cls,spi);
{// Clients check the object protocols (MPSCommandBufferImageCache's init returns nil for a command buffer that is not an MTLCommandBuffer).
  static const char *const conformances[][2]={
   {"NBBuffer","MTLBuffer"},{"NBTexture","MTLTexture"},{"NBLibrary","MTLLibrary"},{"NBFunction","MTLFunction"},
   {"NBComputePipeline","MTLComputePipelineState"},{"NBRenderPipeline","MTLRenderPipelineState"},{"NBSampler","MTLSamplerState"},
   {"NBDepthStencil","MTLDepthStencilState"},{"NBEvent","MTLEvent"},{"NBSharedEvent","MTLSharedEvent"},{"NBFence","MTLFence"},
   {"NBQueue","MTLCommandQueue"},{"NBCommandBuffer","MTLCommandBuffer"},{"NBEncoder","MTLCommandEncoder"},
   {"NBComputeEncoder","MTLComputeCommandEncoder"},{"NBRenderEncoder","MTLRenderCommandEncoder"},{"NBBlitEncoder","MTLBlitCommandEncoder"},
   {"NBHeap","MTLHeap"},{"NBBinaryArchive","MTLBinaryArchive"},{"NBArgumentEncoder","MTLArgumentEncoder"},
   {"NBIndirectCommandBuffer","MTLIndirectCommandBuffer"},{"NBIndirectRenderCommand","MTLIndirectRenderCommand"},
   {"NBIndirectComputeCommand","MTLIndirectComputeCommand"},{"DVMLinearTextureLayout","MTLTextureLayout"},{"NBResourceGroup","MTLResourceGroupSPI"}};
  for(const auto &c:conformances){Class k=objc_getClass(c[0]);Protocol *pr=objc_getProtocol(c[1]);if(k&&pr)class_addProtocol(k,pr);}}
 objc_registerClassPair(cls);
 gDeviceObject=[cls new];
 if(gDeviceObject && iconMetalTrace()) {
  char text[88];
  snprintf(text,sizeof(text),"metal-device %s reg=%llx %.42s",class_getName(cls),(unsigned long long)registryID,name);
  iconMetalText(text);
 }
 return gDeviceObject;
}

// Bare AIR bitcode (no metallib wrapper), which Metal itself refuses: for the bridge's own fixtures only.
extern "C" id native_bridge_metal_library_with_air(const void *bytes,size_t length) {
 NmbLibrary *handle=gDevice?nmb_library_new(gDevice,bytes,length,true):nullptr;if(!handle)return nil;
 NBLibrary *library=[NBLibrary new];library.handle=handle;return library;
}
extern "C" bool native_bridge_metal_shader_cache_stats(NmbShaderCacheStats *out) {
 return gDevice && nmb_device_shader_cache_stats(gDevice,out);
}
extern "C" bool native_bridge_metal_work_stats(uint64_t out[10]) {
 return gDevice && nmb_device_work_stats(gDevice,out);
}

extern "C" size_t native_bridge_metal_status(char *out,size_t size) {
 std::lock_guard<std::mutex> lock(gProblemLock);
 return (size_t)snprintf(out,size,"c%llu/%llu d%llu p%llu x%llu R%llu D%llu F%llu M%llu C%llu B%llu %s | %s",(unsigned long long)gCommits.load(),(unsigned long long)gCommitFailures.load(),(unsigned long long)gCompleted.load(),
  (unsigned long long)gPipelines.load(),(unsigned long long)gProblems.load(),(unsigned long long)gPasses.load(),(unsigned long long)gDraws.load(),(unsigned long long)gFullScreenPasses.load(),(unsigned long long)(gBiggestPass.load()>>10),(unsigned long long)gDispatches.load(),(unsigned long long)gBlits.load(),gLastProblems[0],gLastProblems[1]);
}

static size_t native_bridge_metal_formats_locked(char *out,size_t size) {
 int n=snprintf(out,size,"tex x%llu s%llu/%llu p%llu b%llu f",(unsigned long long)gTextureRefusals.load(),(unsigned long long)gSurfaceTextures.load(),
              (unsigned long long)gSurfaceRefusals.load(),(unsigned long long)gSurfacePlanar.load(),(unsigned long long)gSurfaceB3a8.load());
 for(unsigned i=0;i<gFormatCount && n>0 && (size_t)n<size;i++)n+=snprintf(out+n,size-(size_t)n,"%u ",gFormats[i]);
 return n>0?(size_t)n:0;
}
// The benchmark's rows (native_bridge_metal_benchmark), kept for the telemetry table.
static std::mutex &gBenchLock=*new std::mutex;   // never destroyed (see gAskedLock)
static char gBench[4][96];
static std::atomic<unsigned> gBenchRuns;
extern "C" size_t native_bridge_metal_benchmark(id device,const char *metallib,unsigned pairs,char *out,size_t size) {
 auto now=[]{return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);};
 // the first run fills rows 0-1 (Y, Y1), a later one rows 2-3 (Z, Z1), so a busy and an idle run are both kept
 const unsigned base=gBenchRuns++?2u:0u;
 auto put=[&](unsigned row,const char *format,auto... args){std::lock_guard<std::mutex> lock(gBenchLock);snprintf(gBench[base+row],sizeof gBench[base+row],format,args...);
  if(base)gBench[base+row][0]='Z';};
 // compute: a dependent integer chain (no memory), 100M steps
 uint64_t t=now(),x=0x9e3779b97f4a7c15ull;
 for(uint32_t i=0;i<100000000u;i++){x^=x<<13;x^=x>>7;x^=x<<17;}
 const uint64_t computeUs=(now()-t)/1000;
 // first touch: 32 MiB of fresh anonymous memory (the tablet's free memory is small), one store per 4 KiB page (the kernel's fault and zero-fill), then four memsets of it
 const size_t bytes=32u<<20;
 uint64_t faultUs=0,fillUs=0,shaUs=0;
 void *m=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANON,-1,0);
 if(m!=MAP_FAILED) {
  volatile uint8_t *b=(volatile uint8_t *)m;
  t=now();for(size_t at=0;at<bytes;at+=4096)b[at]=1;faultUs=(now()-t)/1000;
  t=now();for(int k=0;k<4;k++)memset(m,k,bytes);fillUs=(now()-t)/1000;
  unsigned char digest[CC_SHA256_DIGEST_LENGTH];
  t=now();CC_SHA256(m,(CC_LONG)(16u<<20),digest);shaUs=(now()-t)/1000;
  x^=digest[0];
  munmap(m,bytes);
 }
 put(0,"Y cpu=%llums(100M) fault=%lluus/32MiB=%lluns/pg fill=%lluMB/s sha=%lluMB/s %llx",(unsigned long long)(computeUs/1000),
  (unsigned long long)faultUs,(unsigned long long)(faultUs*1000/8192),(unsigned long long)(fillUs?4ull*32*1000000/fillUs:0),
  (unsigned long long)(shaUs?16ull*1000000/shaUs:0),(unsigned long long)(x&0xf));
 // pipelines: the host tool's pairs, in its order
 uint64_t made=0,refused=0,createUs=0,createMax=0,drawUs=0,drawMax=0,libraryUs=0;
 @autoreleasepool {
  id<MTLDevice> dev=(id<MTLDevice>)device;NSError *error=nil;
  t=now();
  id<MTLLibrary> qc=metallib?[dev newLibraryWithURL:[NSURL fileURLWithPath:@(metallib)] error:&error]:nil;
  libraryUs=(now()-t)/1000;
  if(qc) {
   NSArray<NSString *> *names=qc.functionNames;
   id<MTLCommandQueue> queue=[dev newCommandQueue];
   MTLTextureDescriptor *td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:64 height:64 mipmapped:NO];
   td.usage=MTLTextureUsageRenderTarget;
   id<MTLTexture> target=[dev newTextureWithDescriptor:td];
   id<MTLBuffer> zeros=[dev newBufferWithLength:65536 options:MTLResourceStorageModeShared];
   unsigned n=0;
   for(NSString *name in names) {
    if(n>=pairs)break;
    id<MTLFunction> f=[qc newFunctionWithName:name];
    if(f.functionType!=MTLFunctionTypeVertex)continue;
    NSString *fragmentName=[name stringByReplacingOccurrencesOfString:@"_vert_" withString:@"_frag_"];
    if([fragmentName isEqualToString:name] || ![names containsObject:fragmentName])continue;
    ++n;
    MTLRenderPipelineDescriptor *d=[MTLRenderPipelineDescriptor new];
    d.vertexFunction=f;d.fragmentFunction=[qc newFunctionWithName:fragmentName];
    d.colorAttachments[0].pixelFormat=MTLPixelFormatBGRA8Unorm;
    t=now();
    id<MTLRenderPipelineState> state=[dev newRenderPipelineStateWithDescriptor:d error:&error];
    const uint64_t took=(now()-t)/1000;
    if(!state){++refused;continue;}
    ++made;createUs+=took;createMax=std::max(createMax,took);
    t=now();
    MTLRenderPassDescriptor *pass=[MTLRenderPassDescriptor renderPassDescriptor];
    pass.colorAttachments[0].texture=target;pass.colorAttachments[0].loadAction=MTLLoadActionClear;pass.colorAttachments[0].storeAction=MTLStoreActionStore;
    id<MTLCommandBuffer> commands=[queue commandBuffer];
    id<MTLRenderCommandEncoder> encoder=[commands renderCommandEncoderWithDescriptor:pass];
    [encoder setRenderPipelineState:state];
    for(NSUInteger i=0;i<8;++i){[encoder setVertexBuffer:zeros offset:0 atIndex:i];[encoder setFragmentBuffer:zeros offset:0 atIndex:i];}
    [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    [encoder endEncoding];[commands commit];[commands waitUntilCompleted];
    const uint64_t drew=(now()-t)/1000;
    drawUs+=drew;drawMax=std::max(drawMax,drew);
   }
  }
 }
 put(1,"Y1 qc lib=%llums made=%llu refused=%llu create=%llums max=%llums draw=%llums max=%llums",(unsigned long long)(libraryUs/1000),
  (unsigned long long)made,(unsigned long long)refused,(unsigned long long)(createUs/1000),(unsigned long long)(createMax/1000),
  (unsigned long long)(drawUs/1000),(unsigned long long)(drawMax/1000));
 size_t at=0;
 if(out && size) {
  std::lock_guard<std::mutex> lock(gBenchLock);
  out[0]=0;for(unsigned r=base;r<base+2;r++)at+=(size_t)snprintf(out+at,size>at?size-at:0,"%s\n",gBench[r]);
 }
 return at;
}
// The process's threads by the CPU time they used since the last call (the first call: since each began), for the telemetry's TH rows:
// what the process's CPU share in a process listing is made of, taken in the process itself, where a sampling tool on a loaded
// system got 15 to 47 samples in four seconds. Names lose "com.apple.", and "coreanimation." and "metal2vulkan-" become "ca." and
// "m2v-"; a thread without one is its id's low 16 bits.
struct ThreadCpu {uint64_t us;char name[16];};
static unsigned threadCpuTop(ThreadCpu *top,unsigned max,uint64_t *totalUs,uint64_t *windowUs) {
 static std::mutex lock;
 static std::unordered_map<uint64_t,uint64_t> last;
 static uint64_t lastAt;
 std::lock_guard<std::mutex> hold(lock);
 thread_act_array_t threads=nullptr;mach_msg_type_number_t count=0;
 if(task_threads(mach_task_self(),&threads,&count)!=KERN_SUCCESS)return 0;
 std::unordered_map<uint64_t,uint64_t> seen;
 std::vector<ThreadCpu> used;
 uint64_t total=0;
 for(mach_msg_type_number_t i=0;i<count;i++) {
  thread_identifier_info_data_t id={};mach_msg_type_number_t idCount=THREAD_IDENTIFIER_INFO_COUNT;
  thread_extended_info_data_t info={};mach_msg_type_number_t infoCount=THREAD_EXTENDED_INFO_COUNT;
  if(thread_info(threads[i],THREAD_IDENTIFIER_INFO,(thread_info_t)&id,&idCount)==KERN_SUCCESS &&
     thread_info(threads[i],THREAD_EXTENDED_INFO,(thread_info_t)&info,&infoCount)==KERN_SUCCESS) {
   const uint64_t us=(info.pth_user_time+info.pth_system_time)/1000;
   seen[id.thread_id]=us;
   const auto before=last.find(id.thread_id);
   const uint64_t delta=before==last.end()?us:us>before->second?us-before->second:0;
   total+=delta;
   if(delta>=1000) {   // a millisecond or more: the rows show milliseconds
    ThreadCpu t={delta,{}};
    const char *name=info.pth_name;
    if(!strncmp(name,"com.apple.",10))name+=10;
    if(!strncmp(name,"metal2vulkan-",13))snprintf(t.name,sizeof t.name,"m2v-%s",name+13);
    else if(!strncmp(name,"coreanimation.",14))snprintf(t.name,sizeof t.name,"ca.%s",name+14);
    else if(name[0])strlcpy(t.name,name,sizeof t.name);
    else snprintf(t.name,sizeof t.name,"#%04llx",(unsigned long long)(id.thread_id&0xffff));
    for(char &c:t.name)if(c==' ' || c==':')c='_';
    used.push_back(t);
   }
  }
  mach_port_deallocate(mach_task_self(),threads[i]);
 }
 vm_deallocate(mach_task_self(),(vm_address_t)threads,count*sizeof(thread_act_t));
 last.swap(seen);
 const uint64_t now=nowUs();
 *windowUs=lastAt?now-lastAt:0;lastAt=now;*totalUs=total;
 std::sort(used.begin(),used.end(),[](const ThreadCpu &a,const ThreadCpu &b){return a.us>b.us;});
 const unsigned n=(unsigned)std::min<size_t>(used.size(),max);
 for(unsigned i=0;i<n;i++)top[i]=used[i];
 return n;
}
// What this process's Metal calls hold against what the runtime holds for them, MiB, in one row of at most 63 characters (a client's
// text row; the render server's telemetry too): "Ma" textures/count buffers/count heaps | the runtime's pooled blocks/placed in them,
// empty kept blocks, dedicated blocks, host imports, Turnip's cache of freed BOs. What the kernel's blobs hold past all of it is
// Turnip's own (command streams, shaders).
extern "C" size_t nmb_memory_row(char *out,size_t size) {
 if(!out || !size)return 0;
 out[0]=0;
 uint64_t mc[10]={};
 if(!gDevice || !nmb_device_memory_counts(gDevice,mc))return 0;
 uint64_t bc[8]={};
 static void *turnip=gLoaderPath.empty()?nullptr:dlopen(gLoaderPath.c_str(),RTLD_NOW|RTLD_NOLOAD);
 static void (*cacheStats)(uint64_t *)=turnip?(void (*)(uint64_t *))dlsym(turnip,"tu_darwin_bo_cache_stats"):nullptr;
 if(cacheStats)cacheStats(bc);
 auto mib=[](int64_t b){return (long long)(b>>20);};
 // The heap past the GPU's: the runtime's (its counting allocator), every malloc zone's in use, and the process's footprint.
 uint64_t heap[2]={};nmb_heap_counts(heap);
 malloc_statistics_t zones={};malloc_zone_statistics(nullptr,&zones);
 task_vm_info_data_t vm={};mach_msg_type_number_t vmCount=TASK_VM_INFO_COUNT;
 const uint64_t footprint=task_info(mach_task_self(),TASK_VM_INFO,(task_info_t)&vm,&vmCount)==KERN_SUCCESS?vm.phys_footprint:0;
 const int n=snprintf(out,size,"Ma t%lld/%lld b%lld/%lld h%lld|p%llu/%llu e%llu d%llu i%llu c%llu|r%llu/%lluk z%llu f%llu",
  mib(gAskedBytes[0].load()),(long long)gAskedCount[0].load(),mib(gAskedBytes[1].load()),(long long)gAskedCount[1].load(),
  mib(gAskedBytes[2].load()),(unsigned long long)(mc[0]>>20),(unsigned long long)(mc[1]>>20),(unsigned long long)(mc[2]>>20),
  (unsigned long long)(mc[3]>>20),(unsigned long long)(mc[4]>>20),(unsigned long long)(bc[5]>>20),(unsigned long long)(heap[0]>>20),
  (unsigned long long)(heap[1]>>10),(unsigned long long)(zones.size_in_use>>20),(unsigned long long)(footprint>>20));
 return n>0?(size_t)n:0;
}
// The render pass instances this process's device began and why its passes split (the client memory file, startMemoryWriter).
extern "C" size_t nmb_split_row(char *out,size_t size) {
 if(!out || !size)return 0;
 out[0]=0;
 uint64_t c[13]={};
 if(!gDevice || !nmb_device_split_counts(gDevice,c))return 0;
 const int n=snprintf(out,size,"splits commits %llu (sched held %llu capped %llu) ins %llu inl %llu | bar %llu (unneeded %llu) tile %llu tmem %llu att %llu fb %llu ml %llu pend %llu exec %llu vis %llu shape %llu\n",
  (unsigned long long)gCommits.load(),(unsigned long long)schedpace::gHeld.load(),(unsigned long long)schedpace::gCapped.load(),(unsigned long long)c[0],(unsigned long long)c[11],(unsigned long long)c[1],(unsigned long long)c[12],(unsigned long long)c[2],(unsigned long long)c[3],
  (unsigned long long)c[4],(unsigned long long)c[5],(unsigned long long)c[6],(unsigned long long)c[7],(unsigned long long)c[8],
  (unsigned long long)c[9],(unsigned long long)c[10]);
 return n>0?(size_t)n:0;
}
// The `count` largest counted textures and buffers, one line each: MiB (two decimals), then a texture's size, format, levels, samples,
// array length, usage and options, or a buffer's options (the client memory file, startMemoryWriter).
extern "C" size_t nmb_memory_top(char *out,size_t size,unsigned count) {
 if(!out || !size)return 0;
 out[0]=0;
 std::vector<AskedRecord> records;
 {std::lock_guard<std::mutex> lock(gAskedLock);records.reserve(gAskedLive.size());for(auto &entry:gAskedLive)records.push_back(entry.second);}
 std::sort(records.begin(),records.end(),[](const AskedRecord &a,const AskedRecord &b){return a.bytes>b.bytes;});
 size_t at=0;
 for(unsigned i=0;i<records.size() && i<count;i++) {
  const AskedRecord &r=records[i];const NmbTextureDescriptor &t=r.texture;
  const int n=r.isTexture?
   snprintf(out+at,size-at,"tex %.2f %llux%llux%llu f%llu L%llu s%llu a%llu u%llx o%llx%s\n",r.bytes/1048576.0,(unsigned long long)t.width,
    (unsigned long long)t.height,(unsigned long long)t.depth,(unsigned long long)t.format,(unsigned long long)t.levels,(unsigned long long)t.samples,
    (unsigned long long)t.array_length,(unsigned long long)t.usage,(unsigned long long)t.options,t.framebuffer_only?" fbonly":""):
   snprintf(out+at,size-at,"buf %.2f o%llx\n",r.bytes/1048576.0,(unsigned long long)t.options);
  if(n<=0 || (size_t)n>=size-at)break;
  at+=(size_t)n;
 }
 return at;
}
// The telemetry table the plugin streams to the kernel's log: newline-separated rows of at most 90 characters. The kernel keeps the
// first 48 rows, so the rows come in the order of what a boot is read for: where the GPU memory is, what was compiled and what it
// cost, which threads used the CPU, the last problems, then the frame work and the last command buffers.
extern "C" size_t native_bridge_metal_telemetry(char *out,size_t size) {
 size_t at=0;out[0]=0;
 auto row=[&](const char *format,auto... args){
  char text[200];int n=snprintf(text,sizeof text,format,args...);if(n<=0)return;if(n>90)n=90;
  if(at+(size_t)n+2>=size)return;memcpy(out+at,text,(size_t)n);at+=(size_t)n;out[at++]='\n';out[at]=0;};
 auto ms=[](uint64_t us){return (unsigned long long)(us/1000);};
 using ull=unsigned long long;
 // Turnip's own counters, once the runtime has loaded it.
 static void *turnip;
 static void (*cacheStats)(uint64_t *),(*modeStats)(uint64_t *),(*sideStats)(uint64_t *);
 if(!turnip && !gLoaderPath.empty() && (turnip=dlopen(gLoaderPath.c_str(),RTLD_NOW|RTLD_NOLOAD))) {
  cacheStats=(void (*)(uint64_t *))dlsym(turnip,"tu_darwin_bo_cache_stats");
  modeStats=(void (*)(uint64_t *))dlsym(turnip,"tu_render_mode_stats");
  sideStats=(void (*)(uint64_t *))dlsym(turnip,"tu_gmem_side_stats");
 }
 // ---- where this process's GPU memory is ----
 if(gDevice) {
  // MiB: the runtime's pooled blocks (placed in them), empty kept blocks and spares, dedicated blocks, host imports, allocated so
  // far; live pooled and dedicated block counts; GPU pool blocks made and released; then Turnip's cache of freed BOs now and at
  // most (tu_darwin_bo_cache_stats). The kernel's [gpu objects] and [bo owners] rows have the process's own BOs: what is neither
  // the runtime's nor the cache's is Turnip's own (command streams, shaders, the attachments it backs itself: the ML row).
  uint64_t mc[10]={},bc[8]={};
  if(cacheStats)cacheStats(bc);
  if(nmb_device_memory_counts(gDevice,mc)) {
   // (tr: kept empty blocks trimmed, in place of the GPU pool blocks made and released, which stay 0 on this board: the row has 90 characters)
   row("MEM pool %llu(%llu) empty %llu ded %llu imp %llu alloc %llu | blk %llu/%llu tr %llu | tuc %llu/%llu n%llu/%llu",
    (ull)(mc[0]>>20),(ull)(mc[1]>>20),(ull)(mc[2]>>20),(ull)(mc[3]>>20),(ull)(mc[4]>>20),(ull)(mc[5]>>20),(ull)mc[6],(ull)mc[7],
    (ull)gTrimmedBlocks.load(),(ull)(bc[5]>>20),(ull)(bc[6]>>20),(ull)bc[2],(ull)bc[3]);
   char asked[96];
   if(nmb_memory_row(asked,sizeof asked))row("%s",asked);
  }
  // Turnip's BO cache: lookups, hits (an allocation served without a kernel call), inserts, evictions, whole flushes (memory pressure).
  if(cacheStats)row("TUC look %llu hit %llu put %llu evict %llu flush %llu",(ull)bc[0],(ull)bc[1],(ull)bc[2],(ull)bc[3],(ull)bc[4]);
  // The same blocks by size (nmb_device_memory_kinds): how many of at most 16, 32, 40, 48, 56 and 64 MiB and of more, for the
  // pooled blocks in use and those kept empty (MK), the spare image blocks and the dedicated blocks of an image, with their MiB
  // (MKb), and the dedicated blocks of a buffer with theirs and buffers' own imported pages (MKc). A full-screen 3048x2032
  // RGBA16Float image is 47.3 MiB, a pooled block grows from 4 to 64 MiB.
  uint64_t mk[48]={};
  if(nmb_device_memory_kinds(gDevice,mk)) {
   auto classes=[&](char *text,size_t bytes,const uint64_t *c){
    snprintf(text,bytes,"%llu/%llu/%llu/%llu/%llu/%llu/%llu",(ull)c[0],(ull)c[1],(ull)c[2],(ull)c[3],(ull)c[4],(ull)c[5],(ull)c[6]);};
   char a[40],b[40];
   classes(a,sizeof a,mk);classes(b,sizeof b,mk+7);
   row("MK 16/32/40/48/56/64/+ pool %s empty %s",a,b);
   classes(a,sizeof a,mk+14);classes(b,sizeof b,mk+21);
   row("MKb spare %s %lluM | dedi %s %lluM",a,(ull)(mk[35]>>20),b,(ull)(mk[36]>>20));
   classes(a,sizeof a,mk+28);
   row("MKc dedb %s %lluM | own pages %llu %lluM",a,(ull)(mk[37]>>20),(ull)mk[46],(ull)(mk[47]>>20));
   // Lazily allocated memory (Metal's memoryless attachments): the blocks with a placement, their MiB, how many of them the driver
   // backed and the MiB it backed (a pass that rendered the attachment outside tile memory); then the same of the blocks kept
   // empty or spare. Backed MiB here are buffer objects Turnip made itself, inside the runtime's pool, empty and dedicated figures.
   row("ML lazy used %llu %lluM backed %llu %lluM | kept %llu %lluM backed %llu %lluM",(ull)mk[38],(ull)(mk[39]>>20),(ull)mk[40],
    (ull)(mk[41]>>20),(ull)mk[42],(ull)(mk[43]>>20),(ull)mk[44],(ull)(mk[45]>>20));
  }
  // What the process declared discardable (notePurgeable): requests on buffers/textures/heaps, MiB volatile and empty now, MiB ever
  // declared and taken back, the largest object.
  row("PG req %llu/%llu/%llu | vol %lluM empty %lluM | to %lluM back %lluM big %lluM",(ull)gPurgeable[0].load(),
   (ull)gPurgeable[1].load(),(ull)gPurgeable[2].load(),(ull)(gPurgeable[3].load()>>20),(ull)(gPurgeable[4].load()>>20),
   (ull)(gPurgeable[5].load()>>20),(ull)(gPurgeable[6].load()>>20),(ull)(gPurgeable[7].load()>>20));
  // What was done with it (nmb_device_purge_counts): MiB discarded and not placed again now; MiB discarded at memory pressure and
  // by age so far; MiB placed again by a NonVolatile request and by another use; answers of Empty for discarded contents. PGc: of
  // the MiB that became Volatile or Empty, those never discardable because a CPU pointer or GPU address was handed out; what the
  // last pass left, in MiB, because it was in use, had a view or a placed resource, or was not idle long enough; placements again
  // that failed. All zero with the boot argument gpu-purge=0.
  {
   uint64_t pg[16]={};
   (void)nmb_device_purge_counts(gDevice,pg);
   row("PGb out %lluM | pres %lluM age %lluM | again %lluM use %lluM | empty %llu",(ull)(pg[9]>>20),(ull)(pg[1]>>20),(ull)(pg[3]>>20),
    (ull)(pg[5]>>20),(ull)(pg[7]>>20),(ull)pg[8]);
   row("PGc decl %lluM pin %lluM | left use %lluM tie %lluM young %lluM | fail %llu",(ull)(pg[10]>>20),(ull)(pg[11]>>20),
    (ull)(pg[12]>>20),(ull)(pg[13]>>20),(ull)(pg[14]>>20),(ull)pg[15]);
  }
  // Commands that named a discarded resource whose caller had not set it NonVolatile (noteLateUse): how many in all, then the first
  // two distinct callers, each with its count and its return addresses as image+offset. No row while there was none.
  if(gLateUseCount.load()) {
   LateUse sites[2];unsigned n;
   {std::lock_guard<std::mutex> lock(gLateUseLock);n=std::min(gLateUseSites,2u);memcpy(sites,gLateUses,sizeof(LateUse)*n);}
   for(unsigned i=0;i<n;i++) {
    char text[10][32]={};
    for(int f=0;f<sites[i].depth;f++)lateUseFrame(sites[i].frames[f],text[f],sizeof text[f]);
    row("PU%u all %llu n%llu %s %s %s",i,(ull)gLateUseCount.load(),(ull)sites[i].count,text[0],text[1],text[2]);
    row("PU%ub %s %s %s %s",i,text[3],text[4],text[5],text[6]);
   }
  }
  // The system's memory pressure events this process got (warnings, critical ones) and the blocks the runtime gave back at them;
  // then the surface imports held between frames and their MiB, which go back at such an event, and how often Turnip emptied its BO
  // cache (at its own pressure events and when an allocation failed).
  {
   uint64_t held=0,heldBytes=0;
   {std::lock_guard<std::mutex> lock(gSurfaceImportLock);
    gHeldImports.forEach([&](const SurfaceImportKey &key,const auto &){++held;heldBytes+=key.bytes;});}
   row("PE warn %llu crit %llu freed %llu | imports held %llu %lluM | tuc flush %llu",(ull)gPressureEvents[0].load(),
    (ull)gPressureEvents[1].load(),(ull)gPressureEvents[2].load(),(ull)held,(ull)(heldBytes>>20),(ull)bc[4]);
  }
  // Two-plane YCbCr surface textures (video frames; bridge patch 0035): made over their planes alone and made with a converted
  // image, images made later at a slot binding that could not read the planes in place, textures another call made whole, the
  // converted images alive and their MiB; then why a texture kept its image: the device, the layout, a swizzle, the planes'
  // offset, their element count, planes past the surface, no texel buffer view. Only once such a texture was made.
  {
   uint64_t yc[14]={};
   if(nmb_ycbcr_surface_counts(gDevice,yc) && (yc[0] || yc[1]))
    row("YC planes %llu conv %llu later %llu whole %llu | img %llu %lluM | kept %llu/%llu/%llu/%llu/%llu/%llu/%llu",(ull)yc[0],(ull)yc[1],
     (ull)yc[2],(ull)yc[3],(ull)yc[4],(ull)(yc[5]>>20),(ull)yc[7],(ull)yc[8],(ull)yc[9],(ull)yc[10],(ull)yc[11],(ull)yc[12],(ull)yc[13]);
  }
  // How Turnip rendered the passes (tu_render_mode_stats): GMEM passes and their Mpx, SYSMEM passes the autotuner chose and theirs,
  // SYSMEM passes for another reason and theirs, then GMEM passes with an attachment loaded or stored over its texels alone.
  {
   uint64_t rm[8]={};
   if(modeStats) {
    modeStats(rm);
    row("RM gmem %llu %lluM | sys auto %llu %lluM other %llu %lluM | exact %llu",(ull)rm[0],(ull)(rm[1]/1000),(ull)rm[2],
     (ull)(rm[3]/1000),(ull)rm[4],(ull)(rm[5]/1000),(ull)rm[6]);
   }
  }
  // Where passes cost more than one pass in tile memory: passes begun as instances, split inline; instance splits for a barrier, tile
  // memory, a memoryless write, a pending pipeline; stand-ins made and MiB; stand-in copies, of them at draws.
  uint64_t pc[10]={};
  if(nmb_device_pass_counts(gDevice,pc))
   row("PS ins %llu inl %llu | bar %llu tile %llu ml %llu pend %llu | sti %llu %lluM cp %llu/%llu",(ull)pc[0],(ull)pc[1],(ull)pc[2],
    (ull)pc[3],(ull)pc[4],(ull)pc[5],(ull)pc[6],(ull)(pc[7]>>20),(ull)pc[8],(ull)pc[9]);
  // Who allocated the device memory (4 MiB or more at once, so far, freed since or not): the three call stacks with the most bytes,
  // as MiB, allocations and return addresses relative to their image (+offset in the plugin, whose link map NativeAdrenoMetal.map
  // names them; *offset in another).
  {
   uint64_t sites[3*12]={};
   const size_t n=nmb_allocation_sites(sites,3);
   for(size_t i=0;i<n;++i) {
    const uint64_t *site=sites+i*12;
    char frames[10][12]={};
    for(unsigned f=0;f<10 && site[2+f];++f) {
     Dl_info info={};
     const bool found=dladdr((const void *)site[2+f],&info) && info.dli_fbase;
     static Dl_info self={};static bool selfFound=dladdr((const void *)&nmb_allocation_sites,&self);
     const bool mine=found && selfFound && info.dli_fbase==self.dli_fbase;
     snprintf(frames[f],sizeof frames[f],"%c%llx",mine?'+':'*',(ull)(found?site[2+f]-(uint64_t)info.dli_fbase:site[2+f]));
    }
    row("MA%zu %lluM n%llu %s %s %s %s %s",i,(ull)(site[0]>>20),(ull)site[1],frames[0],frames[1],frames[2],frames[3],frames[4]);
    row("MA%zub %s %s %s %s %s",i,frames[5],frames[6],frames[7],frames[8],frames[9]);
   }
  }
 }
 // ---- what was compiled, and what it cost ----
 row("T pipeline n=%llu total=%llums max=%llums",(ull)gTimePipeline.count.load(),ms(gTimePipeline.total.load()),ms(gTimePipeline.slowest.load()));
 row("T library n=%llu total=%llums max=%llums",(ull)gTimeLibrary.count.load(),ms(gTimeLibrary.total.load()),ms(gTimeLibrary.slowest.load()));
 row("T compile n=%llu total=%llums max=%llums cached=%llu",(ull)gTimeCompile.count.load(),ms(gTimeCompile.total.load()),
  ms(gTimeCompile.slowest.load()),(ull)gCompileCached.load());
 row("T function n=%llu total=%llums max=%llums",(ull)gTimeFunction.count.load(),ms(gTimeFunction.total.load()),ms(gTimeFunction.slowest.load()));
 if(gDevice) {
  // The driver pipelines the runtime made (nmb_device_pipeline_counts): VkPipelines in all, those made at a state's creation and how
  // many of those a draw or dispatch took, those made at a draw or dispatch (a host step: the ones a frame waits for); the driver's
  // time in its graphics and compute pipeline makings; functions translated and shader modules made. Shader priming's makings are
  // in these too (the PR row has its count).
  uint64_t vp[8]={};
  if(nmb_device_pipeline_counts(gDevice,vp))
   row("VP made %llu create %llu/%llu step %llu | drv gfx %llums cmp %llums | fn %llu mod %llu",(ull)vp[0],(ull)vp[1],(ull)vp[2],
    (ull)vp[3],(ull)(vp[4]/1000000),(ull)(vp[5]/1000000),(ull)vp[6],(ull)vp[7]);
  // The runtime's creation log's VkPipeline makings, where a host tool turned it on (METAL2VULKAN_LOG_PIPELINES; the plugin leaves it
  // off), and its shader cache: hits, misses and writes, then the device's messages by severity.
  uint64_t work[10]={};
  if(nmb_device_work_stats(gDevice,work)) {
   if(work[0])
    row("V vkpipe n=%llu total=%llums max=%llums waited=%llums failed=%llu",(ull)work[0],ms(work[1]),ms(work[2]),ms(work[3]),(ull)work[4]);
   row("V cache hit%llu miss%llu wr%llu | msg i%llu w%llu",(ull)work[7],(ull)work[8],(ull)work[9],(ull)work[5],(ull)work[6]);
  }
  // The shader cache's full counts (nmb_device_shader_cache_detail): functions found/translated, driver data found/unchanged, render pipelines found/compiled, entries
  // rejected, unreadable, handed to the directory (queued, written on the asking thread), bytes written, failed writes, evictions, the driver's own
  // pipeline cache: loads, saves, hits, misses.
  uint64_t sc[24]={};
  if(nmb_device_shader_cache_detail(gDevice,sc)) {
   row("SC fn %llu/%llu data %llu/%llu rp %llu/%llu rej %llu rd-fail %llu",(ull)sc[2],(ull)sc[3],(ull)sc[4],(ull)sc[5],(ull)sc[6],(ull)sc[7],
    (ull)sc[8],(ull)sc[9]);
   row("SCb wr %llu q %llu thr %llu %lluK wfail %llu evict %llu qhit %llu | drv load %llu save %llu hit %llu miss %llu",(ull)sc[10],(ull)sc[11],
    (ull)sc[12],(ull)(sc[13]>>10),(ull)sc[15],(ull)sc[16],(ull)sc[14],(ull)sc[17],(ull)sc[20],(ull)sc[18],(ull)sc[19]);
   row("SCc drv truncated %llu mismatched %llu",(ull)sc[21],(ull)sc[22]);
  }
 }
#if !TARGET_OS_OSX
 row("PR compiling=%u libs=%u/%u made=%u rate=%u resumed=%u",native_prime_compiling,native_prime_libraries_done,native_prime_libraries_total,native_prime_made,native_prime_rate,native_prime_functions_resumed);
 row("PRc state=%u failed=%u refused=%u bad=%u missing=%u",native_prime_pass_complete,native_prime_libraries_failed,
  native_prime_functions_refused,native_prime_functions_skipped,native_prime_inventory_failed);
#endif
 // Priming's reach and the system shader cache. PRb: the pass's scope (1 the bundles loaded here, 2 the whole system), the libraries
 // it compiled itself, those it leaves out (other GPUs' driver bundles, or not loaded here), the system cache's state here (0 not
 // named, 1 read, 2 filled by this process, 3 refused) and what this process published: the entries and KiB its cache directory
 // took while it is the system layer. SY, in a process that reads the layer: the entries it answered, their KiB, the contents
 // refused, the levels refused for owner or mode, and the compiler replies it answered.
 {
  uint64_t sc[24]={},sy[4]={};
  if(gDevice)(void)nmb_device_shader_cache_detail(gDevice,sc);
  (void)nmb_system_cache_counts(sy);
#if !TARGET_OS_OSX
  row("PRb scope=%u primed=%u left=%u | system %d pub %llu/%lluK",native_prime_scope,native_prime_libraries_primed,
   native_prime_libraries_skipped,gSystemCacheState,(ull)(gSystemCacheState==2?sc[11]+sc[12]:0),(ull)(gSystemCacheState==2?sc[13]>>10:0));
#else
  row("SY system %d pub %llu/%lluK",gSystemCacheState,(ull)(gSystemCacheState==2?sc[11]+sc[12]:0),(ull)(gSystemCacheState==2?sc[13]>>10:0));
#endif
  if(gSystemCacheState==1 || gSystemCacheState==3)
   row("SY read %llu/%lluK rej %llu refused %llu replies %llu",(ull)sy[0],(ull)(sy[3]>>10),(ull)sy[1],(ull)sy[2],(ull)gCompileSystem.load());
 }
 if(gDevice) {
  uint64_t fast[15]={};
  if(nmb_device_fast_path_counts(gDevice,fast)) {
   row("FP group %llu/%llu pools %llu/%llu linear %llu/%llu evict %llu",(ull)fast[0],(ull)fast[1],(ull)fast[2],(ull)fast[3],
    (ull)fast[4],(ull)fast[5],(ull)fast[6]);
   if(fast[9]==UINT64_MAX)row("CM calls %llu total %lluus",(ull)fast[7],(ull)fast[8]);
   else row("CM calls %llu us %llu/%llu/%llu/%llu/%llu/%llu/%llu",(ull)fast[7],(ull)fast[8],(ull)fast[9],(ull)fast[10],(ull)fast[11],
    (ull)fast[12],(ull)fast[13],(ull)fast[14]);
  }
  // The warm pass (records warmed, failed, unread, KiB of driver data) and where work ran: scheduler passes and batches at commit, render
  // log waits, encoder ends on the lowering thread.
  uint64_t flow[8]={};
  if(nmb_device_flow_counts(gDevice,flow))
   row("FL w %llu/%llu/%llu %lluK cm %llu/%llu lw %llu le %llu",(ull)flow[0],(ull)flow[1],(ull)flow[2],(ull)(flow[3]>>10),(ull)flow[4],
    (ull)flow[5],(ull)flow[6],(ull)flow[7]);
 }
 // ---- which threads used the CPU since the last table ----
 {
  ThreadCpu top[6]={};uint64_t total=0,window=0;
  const unsigned n=threadCpuTop(top,6,&total,&window);
  if(n) {
   char text[2][80]={};
   for(unsigned i=0;i<n;i++) {
    char *line=text[i/3];const size_t used=strlen(line);
    snprintf(line+used,sizeof text[0]-used," %s:%llu",top[i].name,ms(top[i].us));
   }
   row("TH cpu %llums in %llums |%s",ms(total),ms(window),text[0]);
   if(text[1][0])row("THb%s",text[1]);
  }
 }
 // ---- the last problems ----
 {
  std::lock_guard<std::mutex> lock(gProblemLock);
  row("P0 %.86s",gLastProblems[0]);if(strlen(gLastProblems[0])>86)row("P0b %.86s",gLastProblems[0]+86);
  row("P1 %.86s",gLastProblems[1]);if(strlen(gLastProblems[1])>86)row("P1b %.86s",gLastProblems[1]+86);
  char formats[160];native_bridge_metal_formats_locked(formats,sizeof formats);row("F %.86s",formats);
 }
 if(gDevice) {
  char warning[200];size_t n=nmb_last_warning(warning,sizeof warning);
  if(n){row("W %.86s",warning);if(n>86)row("Wb %.86s",warning+86);}
 }
 // ---- the frame work ----
 {std::lock_guard<std::mutex> lock(gBenchLock);for(unsigned r=0;r<4;r++)if(gBench[r][0])row("%.90s",gBench[r]);}
 row("S c%llu/%llu d%llu p%llu x%llu R%llu D%llu F%llu M%lluk C%llu B%llu",(ull)gCommits.load(),(ull)gCommitFailures.load(),
  (ull)gCompleted.load(),(ull)gPipelines.load(),(ull)gProblems.load(),(ull)gPasses.load(),
  (ull)gDraws.load(),(ull)gFullScreenPasses.load(),(ull)(gBiggestPass.load()>>10),
  (ull)gDispatches.load(),(ull)gBlits.load());
 // The screen-size passes that ended: how many, those whose draws' scissors reach 90 % of the target, those that drew nothing; then the
 // targets' megapixels and the megapixels inside the draws' scissors (a bound from above on what the passes drew on).
 row("SA big %llu whole %llu empty %llu | target %lluM scissors %lluM | tile pipelines %llu dispatches %llu",(ull)gBigPassesEnded.load(),
  (ull)gBigPassesWhole.load(),(ull)gBigPassesEmpty.load(),(ull)(gBigPassTargetPixels.load()/1000000),(ull)(gBigPassScissorPixels.load()/1000000),
  (ull)gTilePipelines.load(),(ull)gTileDispatches.load());
 row("G commit-to-complete n=%llu total=%llums max=%llums mean=%lluus",(ull)gTimeEncodeToCommit.count.load(),ms(gTimeEncodeToCommit.total.load()),
  ms(gTimeEncodeToCommit.slowest.load()),(ull)(gTimeEncodeToCommit.count.load()?gTimeEncodeToCommit.total.load()/gTimeEncodeToCommit.count.load():0));
 for(int k=0;k<3;k++) {
  const std::atomic<uint64_t> *bins=k==0?gHistFrameGpu:k==1?gHistOtherGpu:gHistFrameEncode;
  row("H %s <1=%llu <2=%llu <4=%llu <8=%llu <16=%llu <32=%llu <64=%llu <128=%llu <256=%llu more=%llu",k==0?"frame-gpu":k==1?"other-gpu":"frame-enc",
   (ull)bins[0].load(),(ull)bins[1].load(),(ull)bins[2].load(),(ull)bins[3].load(),
   (ull)bins[4].load(),(ull)bins[5].load(),(ull)bins[6].load(),(ull)bins[7].load(),
   (ull)bins[8].load(),(ull)bins[9].load());
 }
 row("J scheduled wait n=%llu total=%llums max=%llums",(ull)gTimeWaitScheduled.count.load(),ms(gTimeWaitScheduled.total.load()),ms(gTimeWaitScheduled.slowest.load()));
 row("J completed wait n=%llu total=%llums max=%llums t=%llu",(ull)gTimeWaitCompleted.count.load(),ms(gTimeWaitCompleted.total.load()),ms(gTimeWaitCompleted.slowest.load()),(ull)gWaitTimeouts.load());
 row("J resource wait n=%llu total=%llums max=%llums",(ull)gTimeResourceWait.count.load(),ms(gTimeResourceWait.total.load()),ms(gTimeResourceWait.slowest.load()));
 row("J resource checks=%llu skipped=%llu",(ull)gResourceChecks.load(),(ull)gResourceSkipped.load());
 row("J surface cache n=%llu bytes=%llu dup=%llu us=%llu max=%llu",(ull)gTimeSurfaceFlush.count.load(),
  (ull)gSurfaceFlushBytes.load(),(ull)gSurfaceFlushDuplicates.load(),
  (ull)gTimeSurfaceFlush.total.load(),(ull)gTimeSurfaceFlush.slowest.load());
 if(gDevice) {
  // What held the runtime's batches back from the GPU (nmb_device_scheduler_counts): heads held for a host step and of them at their
  // gate (the GPU drained first), for an event value, behind an earlier commit; batches held and for how long; grouped submissions,
  // their batches, groups kept pending and sent with nothing ready; then batches submitted with 0, 1, 2-3, 4+ earlier ones pending.
  uint64_t qs[16]={};
  if(nmb_device_scheduler_counts(gDevice,qs)) {
   row("Q host %llu gate %llu ev %llu early %llu | held %llu %llums | grp %llu/%llu kept %llu idle %llu",(ull)qs[0],(ull)qs[1],
    (ull)qs[2],(ull)qs[3],(ull)qs[4],(ull)(qs[5]/1000000),(ull)qs[6],(ull)qs[7],(ull)qs[8],(ull)qs[9]);
   row("Q pending 0:%llu 1:%llu 2-3:%llu 4+:%llu | cb %llu gw %llu sbh %llu",(ull)qs[10],(ull)qs[11],(ull)qs[12],(ull)qs[13],(ull)qs[14],
    (ull)qs[15],(ull)nmb_device_scheduled_behind_host_steps(gDevice));
   row("DH ticketed=%llu sync=%llu",(ull)displayhold::gTicketed.load(),(ull)displayhold::gSync.load());
  }
 }
 row("N no-copy %llu dealloc %llu/%llu surface %llu/%llu",(ull)gNoCopyAll.load(),(ull)gNoCopyReleased.load(),
  (ull)gNoCopyMade.load(),
  (ull)gSurfaceImportsReleased.load(),(ull)gSurfaceImportsMade.load());
 {uint64_t remaps[2]={};if(nmb_no_copy_remaps(remaps))row("N no-copy ranges checked %llu remapped %llu",(ull)remaps[0],(ull)remaps[1]);}
 if(gDevice) {
  // Where textures over buffers and surfaces cost copies: host-page textures in place (of them at Metal's pitch), shadowed for their
  // pitch and for no driver image; shadowed textures, their copies in, texels copied back; host-page render targets shadowed.
  uint64_t tc[8]={};
  if(nmb_device_texture_counts(gDevice,tc))
   row("L inp %llu/%llu rf %llu/%llu sh %llu cp %llu bk %llu rt %llu",(ull)tc[0],(ull)tc[1],(ull)tc[2],
    (ull)tc[3],(ull)tc[4],(ull)tc[5],(ull)tc[6],(ull)tc[7]);
  // Textures over host pages at rows or offsets this GPU's linear images cannot take: how many, MiB, the largest and who made it.
  {
   std::lock_guard<std::mutex> lock(gUnalignedLock);
   if(gUnalignedCount)
    row("TB n%llu %lluM big %ux%u row%u %.20s+%llx",(ull)gUnalignedCount,(ull)(gUnalignedBytes>>20),
     gUnalignedSize[0],gUnalignedSize[1],gUnalignedSize[2],gUnalignedImage,(ull)gUnalignedCaller);
  }
  // The tile-memory side of GMEM loads and stores (tu_gmem_side_stats), per site: 3D store source, 3D load source, 2D store source, input attachment; each
  // transfers / of them with a swap other than WZYX / with MUTABLEEN / of a linear image. The second number must stay 0 for linear images.
  {
   uint64_t gm[16]={};
   if(sideStats) {
    sideStats(gm);
    row("GM s3d %llu/%llu/%llu/%llu l3d %llu/%llu/%llu/%llu",(ull)gm[0],(ull)gm[1],(ull)gm[2],(ull)gm[3],
     (ull)gm[4],(ull)gm[5],(ull)gm[6],(ull)gm[7]);
    row("GMb s2d %llu/%llu/%llu/%llu in %llu/%llu/%llu/%llu",(ull)gm[8],(ull)gm[9],(ull)gm[10],(ull)gm[11],
     (ull)gm[12],(ull)gm[13],(ull)gm[14],(ull)gm[15]);
   }
  }
 }
 {
  // The five most used (pass target, pipeline) format pairs: p target format, s pipeline format, l load action, S an IOSurface, B a screen-size target.
  struct {uint64_t key,n;} top[5]={};
  {std::lock_guard<std::mutex> lock(gPassFormatLock);
   for(unsigned i=0;i<gPassFormatCount;i++)for(unsigned t=0;t<5;t++)if(gPassFormatRows[i].n>top[t].n){for(unsigned u=4;u>t;u--)top[u]=top[u-1];top[t]={gPassFormatRows[i].key,gPassFormatRows[i].n};break;}}
  for(unsigned t=0;t<5 && top[t].n;t++)
   row("DF p%u s%u l%u %s%s n%llu",(unsigned)(top[t].key&0xffff),(unsigned)(top[t].key>>32),(unsigned)(top[t].key>>16&3),top[t].key>>18&1?"S":"-",
    top[t].key>>19&1?"B":"-",(ull)top[t].n);
 }
 {
  std::lock_guard<std::mutex> lock(gProblemLock);
  const SurfaceRefusal &r=gSurfaceLastRefusal;
  if(r.step)row("SR %u %08x %c%c%c%c pl%u/%u o%llx rb%llu a%llx %llux%llu pf%u",r.step,r.format,(char)(r.format>>24),(char)(r.format>>16),(char)(r.format>>8),
   (char)r.format,r.plane,r.planes,(ull)r.offset,(ull)r.row,(ull)r.allocation,(ull)r.width,
   (ull)r.height,r.pixelFormat);
  if(r.step)row("SR layout surface=%llux%llu rotation=%llu framebuffer=%u",(ull)r.surfaceWidth,
   (ull)r.surfaceHeight,(ull)r.rotation,r.framebufferOnly);
  row("ROT imports 0=%llu 1=%llu 2=%llu 3=%llu 4=%llu",(ull)gSurfaceRotations[0].load(),
   (ull)gSurfaceRotations[1].load(),(ull)gSurfaceRotations[2].load(),
   (ull)gSurfaceRotations[3].load(),(ull)gSurfaceRotations[4].load());
 }
 {
  std::lock_guard<std::mutex> lock(gCommitLock);
  const uint32_t newest=(uint32_t)gCommits.load();
  row("%s","Q timing v2: per-buffer API counts; ctc=commit-to-callback; age includes caller idle");
  for(unsigned i=0;i<8;i++) {
   const WaitCaller &w=gWaitCallers[i];
   if(!w.n.load())continue;
   row("WC%u lr=%llx n%u us%llu t=%.23s s=%.27s",i,(ull)w.lr.load(),w.n.load(),(ull)w.us.load(),w.thread,w.symbol);
  }
  for(unsigned i=0;i<4;i++) {
   const FrameAttribution::Bin &b=gAttribution.bins[i];
   if(!b.n)continue;
   row("FA%u n%u I%llu pg%llu enc%llu res%lld kpx%llu hv%u",i,b.n,(ull)(b.sumI/b.n),(ull)(b.sumPg/b.n),
    (ull)(b.sumEnc/b.n),(long long)(b.sumRes/(int64_t)b.n),(ull)(b.sumKpx/b.n),b.heavy);
  }
  for(uint32_t k=0;k<20 && k<newest;k++) {
   const CommitRecord &r=gCommitRing[(newest-k)%32];
   if(r.index!=newest-k)continue;
   // ... then the screen-size passes, those of them drawn whole, and the last one's IOSurface: id, seed, in use.
   row("K%u t=%llu.%03llus rp%u dr%u kpx%llu cs%u bl%u ctc=%lluus B%u/%u s%u q%u u%u",r.index,(ull)(r.committedUs/1000000),
    (ull)((r.committedUs/1000)%1000),r.work.passes,r.work.draws,(ull)(r.work.pixels>>10),r.work.dispatches,r.work.blits,
    (ull)r.callbackUs,r.work.whole,r.work.big,r.work.surface,r.work.seed,r.work.inUse);
   if(k<4)row("E%u age=%lluus scheduled=%lldus",r.index,(ull)r.ageUs,(long long)r.scheduledUs);
  }
 }
 return at;
}

extern "C" uint64_t native_bridge_metal_first_problem(char *out,size_t size) {
 std::lock_guard<std::mutex> lock(gProblemLock);
 if(size)strlcpy(out,gFirstProblem,size);
 return gProblems.load();
}
extern "C" size_t native_bridge_metal_formats(char *out,size_t size) {
 std::lock_guard<std::mutex> lock(gProblemLock);
 return native_bridge_metal_formats_locked(out,size);
}
