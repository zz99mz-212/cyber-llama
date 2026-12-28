#pragma once

// Single-translation-unit inclusion wrapper for the memory_chain router
// implementation during the staged P2-MR4 production-seam rollout.
//
// The router implementation lives in src/cyber/memory_chain_router.cpp and is
// registered in the production build only after operator approval (Make/CMake
// registration is out of scope for the P2-MR4 lane). To make the opt-in seam
// reachable from an existing compiled production translation unit without
// editing build files, this header pulls the implementation into exactly one
// TU. Include this header (or memory_router_production_seam.hpp) in at most
// one translation unit per binary; production registration should replace this
// with a normal linked source entry and drop this wrapper.
//
// No router logic is duplicated or modified here; the existing sealed
// implementation file remains byte-identical so prior receipt file hashes for
// the router module are preserved.

#include "cyber_llama/memory_chain_router.hpp"

#include "../../src/cyber/memory_chain_router.cpp"
