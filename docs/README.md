# AlloFlow Documentation

This directory contains all technical documentation for AlloFlow. Documentation is organized by audience and purpose for easy navigation.

## 🚀 Quick Start (New Users)

**Start here if you're new to AlloFlow:**
1. **[AlloFlow Architecture](AlloFlow_Architecture.md)** - Complete beginner's guide to understanding the system
2. **[Main README](../README.md)** - Project overview and installation instructions
3. **[DeepAllo Integration](DEEPALLO_INTEGRATION.md)** - How we inherit and extend DeepAllo's capabilities

## 📖 Documentation Structure

### For Developers & New Researchers
- **[AlloFlow_Architecture.md](AlloFlow_Architecture.md)** - Complete system architecture guide for beginners
- **[DEEPALLO_INTEGRATION.md](DEEPALLO_INTEGRATION.md)** - Detailed DeepAllo integration documentation
- **[METHODS_LITE.md](METHODS_LITE.md)** - AlloFlow-Lite implementation details
- **[METHODS_FULL.md](METHODS_FULL.md)** - AlloFlow-Full implementation details

### For Scientists & Users
- **[PROTOCOLS.md](PROTOCOLS.md)** - Research protocols and experimental procedures
- **[REPRODUCIBILITY.md](REPRODUCIBILITY.md)** - How to reproduce results
- **[MODEL_CARD.md](MODEL_CARD.md)** - Model performance and limitations
- **[LIMITATIONS.md](LIMITATIONS.md)** - Known limitations and caveats

### For Project Management
- **[INTEGRITY_CHARTER.md](INTEGRITY_CHARTER.md)** - Research integrity principles
- **[THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)** - License compliance documentation
- **[FIGURES_CHECKLIST.md](FIGURES_CHECKLIST.md)** - Publication figure requirements

## 📁 Related Documentation

### Implementation Details
- **[../alloflow_lite/](../alloflow_lite/)** - AlloFlow-Lite specific documentation
- **[../alloflow_full/](../alloflow_full/)** - AlloFlow-Full specific documentation
- **[../third_party/](../third_party/)** - External tool integration docs

### Evaluation & Testing
- **[../evals/](../evals/)** - Benchmarking and evaluation documentation
- **[../ci/](../ci/)** - Continuous integration and testing

### Examples & Scripts
- **[../examples/](../examples/)** - Usage examples and tutorials
- **[../scripts/](../scripts/)** - Helper scripts and utilities

## 📋 Documentation Types

| Type | Purpose | Audience | Examples |
|------|---------|----------|----------|
| **Architecture** | System design and structure | Developers, New researchers | AlloFlow_Architecture.md |
| **Integration** | Third-party tool integration | Developers, Advanced users | DEEPALLO_INTEGRATION.md |
| **Methods** | Scientific methodology | Researchers, Scientists | METHODS_*.md |
| **Protocols** | Experimental procedures | Scientists, Reviewers | PROTOCOLS.md |
| **Management** | Project governance | All stakeholders | INTEGRITY_CHARTER.md |

## 🔄 Documentation Maintenance

### File Organization Rules
1. **Core architecture docs** → `docs/`
2. **Mode-specific docs** → `alloflow_lite/` or `alloflow_full/`
3. **Evaluation docs** → `evals/`
4. **CI/Testing docs** → `ci/`
5. **Third-party docs** → `third_party/`

### Naming Conventions
- **Architecture files**: `AlloFlow_*.md`
- **Method documentation**: `METHODS_*.md`
- **Integration guides**: `*_INTEGRATION.md`
- **Project management**: `PROTOCOLS.md`, `INTEGRITY_CHARTER.md`

### Update Workflow
1. Update relevant documentation when making code changes
2. Keep architecture docs in sync with implementation
3. Update method docs when changing algorithms
4. Maintain integration docs when updating dependencies

## 🆘 Getting Help

1. **New to the project?** Start with [AlloFlow_Architecture.md](AlloFlow_Architecture.md)
2. **Want to understand DeepAllo integration?** Read [DEEPALLO_INTEGRATION.md](DEEPALLO_INTEGRATION.md)
3. **Scientific questions?** Check [PROTOCOLS.md](PROTOCOLS.md) and [METHODS_*.md](METHODS_LITE.md)
4. **Implementation questions?** Look in mode-specific directories
5. **Still stuck?** Open an issue or contact maintainers

---

*Last updated: 2025-01-20*
*Maintainers: AlloFlow Development Team*