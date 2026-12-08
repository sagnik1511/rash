OUTPUT ?=
CXX_STANDARD ?= 20
PKG_CONFIG ?= pkg-config
CMAKE ?= cmake
SHELL := /bin/sh

# Let CMake select the native compiler unless the caller selected one.
next_token_cxx := $(if $(filter default undefined,$(origin CXX)),,$(CXX))

ifneq ($(strip $(filter Windows_NT,$(OS)) $(MSYSTEM)),)
executable_suffix := .exe
build_platform := Windows
else
build_platform := $(shell uname -s)
endif

ifeq ($(build_platform),Darwin)
ifneq ($(filter default undefined,$(origin CXX)),)
CXX := $(if $(shell command -v g++-14),g++-14,clang++)
endif

compiler_name := $(notdir $(lastword $(CXX)))
ifneq ($(filter g++-%,$(compiler_name)),)
platform_compile_flags += -D_Alignof=alignof
endif

# Some standalone toolchains keep the libc++ headers only inside the SDK.
ifneq ($(filter clang++,$(compiler_name)),)
ifeq ($(DEVELOPER_DIR),/Library/Developer/CommandLineTools)
clt_sdk := $(DEVELOPER_DIR)/SDKs/MacOSX.sdk
ifeq ($(wildcard $(DEVELOPER_DIR)/usr/include/c++/v1/algorithm),)
ifneq ($(wildcard $(clt_sdk)/usr/include/c++/v1/algorithm),)
platform_compile_flags += -isysroot "$(clt_sdk)" -isystem "$(clt_sdk)/usr/include/c++/v1"
endif
endif
endif
endif
endif

SMALL ?= $(if $(filter Darwin Linux Windows,$(build_platform)),1,0)
optimization_flags := -O2
ifeq ($(SMALL),1)
ifneq ($(executable_suffix),)
optimization_flags += -ffunction-sections -fdata-sections
small_link_flags := -Wl,--gc-sections,--strip-all
else ifeq ($(build_platform),Darwin)
small_link_flags := -Wl,-dead_strip,-dead_strip_dylibs,-x
else ifeq ($(build_platform),Linux)
optimization_flags += -ffunction-sections -fdata-sections
small_link_flags := -Wl,--gc-sections,--strip-all,--as-needed
else
$(error SMALL=1 supports macOS, Linux, and Windows UCRT64)
endif
endif

export OUTPUT

.DEFAULT_GOAL := compile
.PHONY: compile next-token next-token-toy FORCE

# Prevent implicit-rule search for the makefile itself.
Makefile: ;

shell_quote = '$(subst ','"'"',$(1))'

define ensure_openblas
	if ! command -v "$(PKG_CONFIG)" >/dev/null 2>&1; then \
		printf 'Install pkg-config to locate OpenBLAS.\n' >&2; exit 1; \
	fi; \
	if ! "$(PKG_CONFIG)" --exists openblas && command -v brew >/dev/null 2>&1; then \
		if prefix=$$(brew --prefix openblas 2>/dev/null); then \
			export PKG_CONFIG_PATH="$$prefix/lib/pkgconfig$${PKG_CONFIG_PATH:+:$$PKG_CONFIG_PATH}"; \
		fi; \
	fi; \
	if ! "$(PKG_CONFIG)" --exists openblas; then \
		printf 'OpenBLAS development files not found. Install OpenBLAS or set PKG_CONFIG_PATH.\n' >&2; exit 1; \
	fi;
endef

define compile_source
	@set -eu; \
	source=$(call shell_quote,$(1)); \
	if [ ! -f "$$source" ]; then \
		printf 'Source file not found: %s\n' "$$source" >&2; exit 2; \
	fi; \
	case "$$source" in /*) ;; *) source="$$PWD/$$source";; esac; \
	case "$$source" in \
		"$$PWD"/tests/*|"$$PWD"/./tests/*) \
			if ! grep -Eq '^[[:space:]]*#[[:space:]]*include[[:space:]]*[<"]([.][.]/)*rash/[^>"]+[.](h|hpp)[>"]' "$$source"; then \
				printf 'Test source %s must directly include a RASH header\n' "$$source" >&2; exit 2; \
			fi ;; \
	esac; \
	output="$$OUTPUT"; \
	if [ -z "$$output" ]; then \
		name=$${source##*/}; output="build/bin/$${name%.*}"; \
	fi; \
	case "$$output" in *.[eE][xX][eE]) ;; *) output="$$output$(executable_suffix)";; esac; \
	$(ensure_openblas) \
	include_dir=$$("$(PKG_CONFIG)" --variable=includedir openblas); \
	library_dir=$$("$(PKG_CONFIG)" --variable=libdir openblas); \
	if [ -z "$$include_dir" ] || [ -z "$$library_dir" ]; then \
		printf 'OpenBLAS metadata is missing its include or library directory.\n' >&2; exit 1; \
	fi; \
	set --; \
	stb_dir="$${source%/*}/vendor/stb"; \
	if [ -f "$$stb_dir/stb_image.h" ]; then \
		set -- -isystem "$$stb_dir"; \
	fi; \
	mkdir -p -- "$$(dirname -- "$$output")"; \
	$(CXX) -std=c++$(CXX_STANDARD) $(optimization_flags) $(platform_compile_flags) $(CPPFLAGS) $(CXXFLAGS) \
		-I"$(CURDIR)" -I"$$include_dir" "$$@" "$$source" \
		$(LDFLAGS) $(small_link_flags) -L"$$library_dir" -lopenblas $(LDLIBS) -o "$$output"; \
	printf 'Built %s\n' "$$output"
endef

next-token next-token-toy:
	@set -eu; \
	$(ensure_openblas) \
	CXX=$(call shell_quote,$(next_token_cxx)) \
	CXXFLAGS=$(call shell_quote,$(strip $(if $(next_token_cxx),$(platform_compile_flags)) $(CPPFLAGS) $(CXXFLAGS))) \
	"$(CMAKE)" -S experiments/next-token-prediction -B "build/$@" \
		-DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD="$(CXX_STANDARD)" \
		-DPKG_CONFIG_EXECUTABLE="$(PKG_CONFIG)" \
		-DRASH_ENABLE_PARQUET=$(if $(filter next-token,$@),ON,OFF) \
		-DRASH_SMALL_BINARIES=$(if $(filter 1,$(SMALL)),ON,OFF); \
	"$(CMAKE)" --build "build/$@" --target trainNextTokenPrediction evalNextTokenPrediction

# With positional sources, let their individual targets handle compilation.
ifeq ($(filter %.cpp,$(MAKECMDGOALS)),)
compile:
	$(call compile_source,tests/aSimpleANNNetwork.cpp)
else
compile: ; @:
endif

%.cpp: FORCE
	$(call compile_source,$@)

FORCE:
