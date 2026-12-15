// SPDX-License-Identifier: BSD-2-Clause-Patent
#include <assert.h>
#include <atomic>
#include <ftw.h>
#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

extern char **environ;

static bool gSandboxActive = false;
static bool gSandboxDenyWrite = false;

extern "C" int sandbox_check(pid_t, const char *operation, int, ...)
{
    if (!operation)
        return gSandboxActive ? 1 : 0;
    return (gSandboxActive && gSandboxDenyWrite) ? 1 : 0;
}

#include "SharedShaderCache.h"

// Include the verbatim override helpers extracted from 0054-turnip-darwin-inproc-shader-cache.patch.
#include "disk_cache_override.inc"

struct FakeEnv {
    const char *shaderDir = nullptr;
    const char *glslDir = nullptr;
    const char *shaderDisable = nullptr;
    const char *glslDisable = nullptr;
};

static const FakeEnv *gFakeEnv = nullptr;

static const char *fakeOption(const char *name)
{
    if (!gFakeEnv)
        return nullptr;
    if (strcmp(name, "MESA_SHADER_CACHE_DIR") == 0)
        return gFakeEnv->shaderDir;
    if (strcmp(name, "MESA_GLSL_CACHE_DIR") == 0)
        return gFakeEnv->glslDir;
    if (strcmp(name, "MESA_SHADER_CACHE_DISABLE") == 0)
        return gFakeEnv->shaderDisable;
    if (strcmp(name, "MESA_GLSL_CACHE_DISABLE") == 0)
        return gFakeEnv->glslDisable;
    return nullptr;
}

static bool fakeBoolOption(const char *name, bool defaultValue)
{
    const char *v = fakeOption(name);
    if (!v)
        return defaultValue;
    return strcmp(v, "1") == 0 || strcmp(v, "true") == 0;
}

#define os_get_option(name) fakeOption(name)
#define os_get_option_secure(name) fakeOption(name)

static std::string resolveMesaCacheDir(const FakeEnv &env)
{
    gFakeEnv = &env;
    const char *path = os_get_option_secure("MESA_SHADER_CACHE_DIR");
    if (!path)
        path = os_get_option_secure("MESA_GLSL_CACHE_DIR");
#include "disk_cache_dir_hook.inc"
    gFakeEnv = nullptr;
    return path ? std::string(path) : std::string();
}

static bool resolveMesaCacheEnabled(const FakeEnv &env)
{
    gFakeEnv = &env;
    const char *envvar_name = "MESA_SHADER_CACHE_DISABLE";
    if (!os_get_option(envvar_name) && os_get_option("MESA_GLSL_CACHE_DISABLE"))
        envvar_name = "MESA_GLSL_CACHE_DISABLE";
#include "disk_cache_enabled_hook.inc"
    const bool disabled = fakeBoolOption(envvar_name, false);
    gFakeEnv = nullptr;
    return !disabled;
}

#undef os_get_option
#undef os_get_option_secure

static int removeEntry(const char *path, const struct stat *, int, struct FTW *)
{
    return remove(path);
}

static void removeTree(const char *path)
{
    nftw(path, removeEntry, 32, FTW_DEPTH | FTW_PHYS);
}

static void testResolveShaderDiskCachePreservesEnviron(const char *root)
{
    char **const beforeEnviron = environ;
    std::vector<const char *> beforeSlots;
    for (char **p = environ; p && *p; ++p)
        beforeSlots.push_back(*p);

    // 1. Writable directory creates <root>/ir3 without touching environ.
    gSandboxActive = false;
    gSandboxDenyWrite = false;
    const std::string writable = std::string(root) + "/writable";
    assert(mkdir(writable.c_str(), 0700) == 0);
    const std::string gotWritable = resolveShaderDiskCacheDir(writable);
    assert(gotWritable == writable + "/ir3");
    struct stat st = {};
    assert(stat(gotWritable.c_str(), &st) == 0 && S_ISDIR(st.st_mode));

    // 2. Sandboxed refusal returns empty string without creating <root>/ir3.
    gSandboxActive = true;
    gSandboxDenyWrite = true;
    const std::string denied = std::string(root) + "/denied";
    assert(mkdir(denied.c_str(), 0700) == 0);
    assert(resolveShaderDiskCacheDir(denied).empty());
    assert(stat((denied + "/ir3").c_str(), &st) != 0);

    // 3. Sandboxed but permitted succeeds.
    gSandboxDenyWrite = false;
    assert(resolveShaderDiskCacheDir(denied) == denied + "/ir3");

    // 4. Read-only directory fails cleanly (when not running as root).
    gSandboxActive = false;
    if (geteuid() != 0) {
        const std::string ro = std::string(root) + "/ro";
        assert(mkdir(ro.c_str(), 0555) == 0);
        assert(resolveShaderDiskCacheDir(ro).empty());
        chmod(ro.c_str(), 0755);
    }

    // 5. Empty root returns empty string.
    assert(resolveShaderDiskCacheDir("").empty());

    // environ array pointer and every slot pointer must remain bit-for-bit identical.
    assert(environ == beforeEnviron);
    size_t idx = 0;
    for (char **p = environ; p && *p; ++p, ++idx) {
        assert(idx < beforeSlots.size());
        assert(*p == beforeSlots[idx]);
    }
    assert(idx == beforeSlots.size());
}

static void testDarwinShaderCacheOverrideAndPrecedence()
{
    char copy[PATH_MAX] = {};

    // Basic dir override.
    disk_cache_set_darwin_override("/tmp/erhai-ir3", false);
    assert(disk_cache_has_darwin_dir_override());
    assert(!disk_cache_is_darwin_disabled());
    assert(disk_cache_copy_darwin_dir_override(copy));
    assert(strcmp(copy, "/tmp/erhai-ir3") == 0);

    // Explicit env var wins over in-process dir, and in-process dir wins when env is unset.
    assert(resolveMesaCacheDir(FakeEnv{}) == "/tmp/erhai-ir3");
    assert(resolveMesaCacheDir(FakeEnv{"/custom/dir", nullptr, nullptr, nullptr}) == "/custom/dir");
    assert(resolveMesaCacheDir(FakeEnv{nullptr, "/legacy/dir", nullptr, nullptr}) == "/legacy/dir");
    assert(resolveMesaCacheEnabled(FakeEnv{}));
    assert(!resolveMesaCacheEnabled(FakeEnv{nullptr, nullptr, "true", nullptr}));

    // Sandbox disable override blocks default fallback when no user env is set.
    disk_cache_set_darwin_override(nullptr, true);
    assert(!disk_cache_has_darwin_dir_override());
    assert(disk_cache_is_darwin_disabled());
    assert(!disk_cache_copy_darwin_dir_override(copy));
    assert(!resolveMesaCacheEnabled(FakeEnv{}));
    assert(resolveMesaCacheDir(FakeEnv{}).empty());

    // Explicit user MESA_SHADER_CACHE_DIR or MESA_SHADER_CACHE_DISABLE=false overrides plugin disable=true.
    assert(resolveMesaCacheEnabled(FakeEnv{"/user/override", nullptr, nullptr, nullptr}));
    assert(resolveMesaCacheEnabled(FakeEnv{nullptr, "/user/glsl", nullptr, nullptr}));
    assert(resolveMesaCacheEnabled(FakeEnv{nullptr, nullptr, "false", nullptr}));

    // PATH_MAX - 1 fits; PATH_MAX fails closed (disabled, never truncated).
    const std::string maxFit(PATH_MAX - 1, 'b');
    disk_cache_set_darwin_override(maxFit.c_str(), false);
    assert(disk_cache_has_darwin_dir_override());
    assert(!disk_cache_is_darwin_disabled());
    assert(disk_cache_copy_darwin_dir_override(copy));
    assert(maxFit == copy);

    const std::string overflow(PATH_MAX, 'a');
    disk_cache_set_darwin_override(overflow.c_str(), false);
    assert(!disk_cache_has_darwin_dir_override());
    assert(disk_cache_is_darwin_disabled());
    assert(!disk_cache_copy_darwin_dir_override(copy));
}

static void testDarwinShaderCacheConcurrency()
{
    const char *const kPathA = "/tmp/cache-alpha-1111111111";
    const char *const kPathB = "/tmp/cache-beta-2222222222";
    std::atomic<bool> stop{false};

    std::thread w1([&]() {
        for (int i = 0; i < 4000; ++i)
            disk_cache_set_darwin_override((i & 1) ? kPathA : nullptr, (i & 1) == 0);
    });
    std::thread w2([&]() {
        for (int i = 0; i < 4000; ++i)
            disk_cache_set_darwin_override((i & 1) ? kPathB : kPathA, false);
    });
    std::thread r1([&]() {
        char buf[PATH_MAX];
        while (!stop.load(std::memory_order_relaxed)) {
            if (disk_cache_copy_darwin_dir_override(buf))
                assert(strcmp(buf, kPathA) == 0 || strcmp(buf, kPathB) == 0);
            (void)disk_cache_has_darwin_dir_override();
            (void)disk_cache_is_darwin_disabled();
        }
    });
    std::thread r2([&]() {
        char buf[PATH_MAX];
        while (!stop.load(std::memory_order_relaxed)) {
            if (disk_cache_copy_darwin_dir_override(buf))
                assert(strcmp(buf, kPathA) == 0 || strcmp(buf, kPathB) == 0);
        }
    });

    w1.join();
    w2.join();
    stop.store(true, std::memory_order_relaxed);
    r1.join();
    r2.join();
}

int main()
{
    char tmpl[] = "/tmp/metal-no-setenv-XXXXXX";
    char *root = mkdtemp(tmpl);
    assert(root != nullptr);

    testResolveShaderDiskCachePreservesEnviron(root);
    testDarwinShaderCacheOverrideAndPrecedence();
    testDarwinShaderCacheConcurrency();

    removeTree(root);
    return 0;
}
