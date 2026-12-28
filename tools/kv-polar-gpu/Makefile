# SPDX-License-Identifier: MIT
# Provenance-Declaration: cyber-llama fork addition (commit 128a487c7, module kv_polar_gpu; rights MIT-llama-fork; base LICENSE MIT, NOTICE.cyber.md).
# Origin: standard-engineering (Vulkan compute decoder tool for the PTQ v1 wire).
# Clean-room: authored for cyber-llama from published algorithms, standard mathematics, public specifications and concept-level design notes; no third-party or sibling-repository code copied (NOTICE.cyber.md section 2).
# Provenance note: author declaration observed on disk; not an independent legal attestation.
# Standalone build for the PTQ v1 Vulkan compute tool.
#
# Not wired into the shared tools/CMakeLists.txt (other lanes edit shared build
# files concurrently). Private builds only:
#
#   make OUT=/tmp/opencode/w13_polar_gpu/build -j2
#
# Requires: g++, Vulkan loader + headers (libvulkan-dev) and glslc
# (shaderc / glslang tools) for the SPIR-V.

REPO       ?= ../..
OUT        ?= build
GLSLC      ?= glslc
XXD        ?= xxd
CXX        ?= g++
CXXFLAGS   ?= -std=c++17 -O2 -Wall -Wextra -Wno-missing-field-initializers -fno-fast-math -ffp-contract=off
CPPFLAGS   ?= -I$(REPO)/include
LDLIBS     ?= -lvulkan

# SAN=1 builds an ASan+UBSan instrumented binary for the leak/UB check.
SAN        ?= 0
ifeq ($(SAN),1)
SANFLAGS   := -fsanitize=address,undefined -fno-omit-frame-pointer -g -O1
else
SANFLAGS   :=
endif

SPV_DIR    := $(OUT)/spv
SPV_EMBED  := $(OUT)/spv_embed.h
TOOL       := $(OUT)/kv_polar_gpu
CODEC_SRC  := $(REPO)/src/cyber/kv_polar_codec.cpp
SHADERS    := ptq_dequant ptq_rotate ptq_attention
# Tiled rotate variants: LS x M (rows per workgroup). tile (shared staging)
# is a runtime push constant.
TILED_CFG  := 64_1 64_4 64_8 128_1 128_4 128_8
TILED      := $(foreach c,$(TILED_CFG),$(SPV_DIR)/ptq_rotate_tiled_$(c).comp.spv)
SPV_ALL    := $(SPV_DIR)/ptq_dequant.comp.spv $(SPV_DIR)/ptq_rotate.comp.spv \
              $(SPV_DIR)/ptq_attention.comp.spv $(TILED)
EMBED_NAMES := ptq_dequant ptq_rotate ptq_attention \
               $(foreach c,$(TILED_CFG),ptq_rotate_tiled_$(c))

.PHONY: all clean
all: $(TOOL)

$(OUT) $(SPV_DIR):
	mkdir -p $@

$(SPV_DIR)/%.comp.spv: shaders/%.comp | $(SPV_DIR)
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

# The tiled rotate shader is one source built at several (local size, row tile)
# combinations for tuning.
define TILED_RULE
$(SPV_DIR)/ptq_rotate_tiled_$(1).comp.spv: shaders/ptq_rotate_tiled.comp | $(SPV_DIR)
	$(GLSLC) -O --target-env=vulkan1.1 $(2) -o $$@ $$<
endef
$(eval $(call TILED_RULE,64_1,-DROT_LS=64 -DROT_M=1))
$(eval $(call TILED_RULE,64_4,-DROT_LS=64 -DROT_M=4))
$(eval $(call TILED_RULE,64_8,-DROT_LS=64 -DROT_M=8))
$(eval $(call TILED_RULE,128_1,-DROT_LS=128 -DROT_M=1))
$(eval $(call TILED_RULE,128_4,-DROT_LS=128 -DROT_M=4))
$(eval $(call TILED_RULE,128_8,-DROT_LS=128 -DROT_M=8))

$(SPV_EMBED): $(SPV_ALL) | $(OUT)
	{ cd $(SPV_DIR) && for s in $(EMBED_NAMES); do $(XXD) -i $$s.comp.spv; done; } > $@

$(TOOL): kv_polar_gpu.cpp $(CODEC_SRC) $(SPV_EMBED) | $(OUT)
	$(CXX) $(CXXFLAGS) $(SANFLAGS) $(CPPFLAGS) -I$(OUT) kv_polar_gpu.cpp $(CODEC_SRC) -o $@ $(LDLIBS)

clean:
	rm -rf $(OUT)
