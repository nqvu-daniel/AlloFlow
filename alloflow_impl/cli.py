#!/usr/bin/env python3
"""
AlloFlow CLI - Enhanced Allosteric Site Prediction

Command-line interface for AlloFlow, building on DeepAllo's proven baseline
with ensemble dynamics and topological features.
"""

import os
import sys
import subprocess
import shutil
from pathlib import Path
from typing import Optional

import click

# Add the project root to path for imports
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


@click.group(invoke_without_command=True)
@click.option('--version', is_flag=True, help='Show version information')
@click.pass_context
def cli(ctx, version):
    """
    AlloFlow: Enhanced Allosteric Site Prediction
    
    Building on DeepAllo's proven 89.66% F1 baseline with:
    • Ensemble dynamics (ProDy NMA)
    • Topological features (persistence diagrams)
    • Calibrated probabilities
    
    Current Status: Development phase - DeepAllo baseline available
    """
    if version:
        click.echo("AlloFlow v0.1.0-dev")
        click.echo("Built on DeepAllo (Khokhar et al., 2025)")
        return
        
    if ctx.invoked_subcommand is None:
        click.echo(ctx.get_help())


@cli.group()
def deepallo():
    """
    DeepAllo baseline commands
    
    Interface to the original DeepAllo implementation for comparison
    and as the foundation for AlloFlow enhancements.
    """
    pass


@deepallo.command()
@click.argument('pdb_id', required=True)
@click.option('--chain', '-c', default='A', help='Chain ID (default: A)')
@click.option('--output-dir', '-o', type=click.Path(), help='Output directory')
@click.option('--verbose', '-v', is_flag=True, help='Verbose output')
def predict(pdb_id: str, chain: str, output_dir: Optional[str], verbose: bool):
    """
    Run DeepAllo prediction on a protein
    
    PDB_ID: 4-character PDB identifier (e.g., 3BCR)
    
    This command runs the original DeepAllo implementation from vendor/deepallo-main/
    and serves as the baseline for AlloFlow enhancements.
    
    Examples:
        alloflow deepallo predict 3BCR
        alloflow deepallo predict 1XYZ --chain B --output-dir results/
    """
    click.echo(f"🔬 Running DeepAllo baseline prediction...")
    click.echo(f"   PDB ID: {pdb_id}")
    click.echo(f"   Chain: {chain}")
    
    # Check if DeepAllo vendor directory exists
    deepallo_dir = PROJECT_ROOT / "vendor" / "deepallo-main"
    if not deepallo_dir.exists():
        click.echo("❌ Error: DeepAllo vendor directory not found!")
        click.echo(f"   Expected: {deepallo_dir}")
        click.echo("   Please ensure vendor/deepallo-main/ exists")
        sys.exit(1)
    
    # Check if inference.py exists
    inference_script = deepallo_dir / "inference.py"
    if not inference_script.exists():
        click.echo("❌ Error: DeepAllo inference.py not found!")
        click.echo(f"   Expected: {inference_script}")
        sys.exit(1)
    
    # Create output directory if specified
    if output_dir:
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        click.echo(f"   Output: {output_path.absolute()}")
    
    click.echo()
    
    try:
        # Change to DeepAllo directory
        original_cwd = os.getcwd()
        os.chdir(deepallo_dir)
        
        # Read the inference.py file to modify PDB_ID and chain
        with open("inference.py", "r") as f:
            content = f.read()
        
        # Create a temporary modified version
        modified_content = content
        
        # Replace the PDB ID and chain ID in the inference script
        import re
        
        # Find and replace pdb_id = "..." line
        pdb_pattern = r'pdb_id\s*=\s*["\'][^"\']*["\']'
        modified_content = re.sub(pdb_pattern, f'pdb_id = "{pdb_id.upper()}"', modified_content)
        
        # Find and replace chain_id = "..." line  
        chain_pattern = r'chain_id\s*=\s*["\'][^"\']*["\']'
        modified_content = re.sub(chain_pattern, f'chain_id = "{chain.upper()}"', modified_content)
        
        # Write temporary modified file
        temp_script = "inference_temp.py"
        with open(temp_script, "w") as f:
            f.write(modified_content)
        
        # Run the modified DeepAllo inference
        cmd = [sys.executable, temp_script]
        
        if verbose:
            click.echo(f"📋 Running command: {' '.join(cmd)}")
            click.echo(f"📁 Working directory: {deepallo_dir}")
            
        click.echo("⏳ Running DeepAllo inference (this may take a few minutes)...")
        
        # Run DeepAllo with real-time output
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1
        )
        
        # Stream output in real-time
        for line in process.stdout:
            if verbose or "Error" in line or "Exception" in line:
                click.echo(f"   {line.rstrip()}")
        
        return_code = process.wait()
        
        # Clean up temporary file
        if Path(temp_script).exists():
            os.remove(temp_script)
        
        if return_code == 0:
            click.echo()
            click.echo("✅ DeepAllo prediction completed successfully!")
            click.echo("📊 Results should be available in the console output above")
            
            if output_dir:
                click.echo(f"📁 Check {output_path} for any generated files")
                
        else:
            click.echo()
            click.echo(f"❌ DeepAllo prediction failed (exit code: {return_code})")
            sys.exit(1)
            
    except KeyboardInterrupt:
        click.echo("\n⏹️  Interrupted by user")
        sys.exit(1)
        
    except Exception as e:
        click.echo(f"\n❌ Error running DeepAllo: {e}")
        sys.exit(1)
        
    finally:
        # Always return to original directory
        os.chdir(original_cwd)
        
        # Clean up temp file if it exists
        temp_file = deepallo_dir / "inference_temp.py"
        if temp_file.exists():
            temp_file.unlink()


@deepallo.command()
def info():
    """
    Show DeepAllo information and status
    
    Display information about the DeepAllo baseline implementation,
    including availability, version, and requirements.
    """
    click.echo("🔬 DeepAllo Baseline Information")
    click.echo("=" * 50)
    
    # Check DeepAllo directory
    deepallo_dir = PROJECT_ROOT / "vendor" / "deepallo-main"
    if deepallo_dir.exists():
        click.echo(f"✅ DeepAllo location: {deepallo_dir}")
        
        # Check key files
        inference_file = deepallo_dir / "inference.py"
        requirements_file = deepallo_dir / "requirements.txt"
        readme_file = deepallo_dir / "README.md"
        
        click.echo(f"✅ inference.py: {'Found' if inference_file.exists() else '❌ Missing'}")
        click.echo(f"✅ requirements.txt: {'Found' if requirements_file.exists() else '❌ Missing'}")
        click.echo(f"✅ README.md: {'Found' if readme_file.exists() else '❌ Missing'}")
        
        # Show Python dependencies status
        click.echo()
        click.echo("📦 Key Dependencies:")
        
        python_packages = [
            "torch",
            "transformers", 
            "xgboost",
            "autogluon",
            "biopython"
        ]
        
        for package in python_packages:
            try:
                __import__(package)
                click.echo(f"   ✅ {package}")
            except ImportError:
                click.echo(f"   ❌ {package} (not installed)")
        
        # Show performance info
        click.echo()
        click.echo("📊 DeepAllo Performance:")
        click.echo("   • F1 Score: 89.66%")
        click.echo("   • Precision: 92.31%") 
        click.echo("   • Recall: 88.14%")
        click.echo("   • Runtime: ~2 minutes per protein")
        
        # Show citation
        click.echo()
        click.echo("📄 Citation:")
        click.echo("   Khokhar et al. (2025) 'DeepAllo: allosteric site prediction")
        click.echo("   using protein language model with multitask learning'")
        click.echo("   Bioinformatics, btaf294")
        
    else:
        click.echo(f"❌ DeepAllo not found at: {deepallo_dir}")
        click.echo("   Please ensure vendor/deepallo-main/ directory exists")


@cli.command()
def status():
    """
    Show AlloFlow development status
    
    Display current implementation status, planned enhancements,
    and development roadmap progress.
    """
    click.echo("🚀 AlloFlow Development Status")
    click.echo("=" * 50)
    
    click.echo("📋 Current Phase: Planning & Setup")
    click.echo()
    
    # Check implementation plan
    impl_plan = PROJECT_ROOT / "IMPLEMENTATION_PLAN.md"
    if impl_plan.exists():
        click.echo("✅ Implementation plan available")
        click.echo(f"   Location: {impl_plan}")
    else:
        click.echo("❌ Implementation plan missing")
    
    # Check scaffold
    scaffold_dir = PROJECT_ROOT / "alloflow"
    if scaffold_dir.exists():
        click.echo("✅ Reference scaffold available")
        click.echo(f"   Location: {scaffold_dir}")
    else:
        click.echo("❌ Reference scaffold missing")
    
    # Check DeepAllo baseline
    deepallo_dir = PROJECT_ROOT / "vendor" / "deepallo-main"
    if deepallo_dir.exists():
        click.echo("✅ DeepAllo baseline available")
    else:
        click.echo("❌ DeepAllo baseline missing")
    
    click.echo()
    click.echo("🎯 Planned Enhancements:")
    click.echo("   • Ensemble dynamics (ProDy NMA)")
    click.echo("   • Topological features (persistence diagrams)")
    click.echo("   • Calibrated probabilities")
    click.echo("   • Enhanced F1 score (target: 91%+ vs 89.66%)")
    
    click.echo()
    click.echo("📅 Implementation Timeline:")
    click.echo("   Day 1: DeepAllo validation & setup")
    click.echo("   Days 2-3: Core components")
    click.echo("   Day 4: Integration pipeline") 
    click.echo("   Day 5: Enhanced model training")
    click.echo("   Day 6: Comparative evaluation")
    
    click.echo()
    click.echo("📚 Next Steps:")
    click.echo("   1. Test DeepAllo baseline: alloflow deepallo predict 3BCR")
    click.echo("   2. Review implementation plan: IMPLEMENTATION_PLAN.md")
    click.echo("   3. Set up development environment")


def main():
    """Entry point for the AlloFlow CLI"""
    cli()


if __name__ == "__main__":
    main()