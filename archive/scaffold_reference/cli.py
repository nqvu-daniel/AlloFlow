"""Command line interface for AlloFlow."""

import asyncio
import json
import sys
from pathlib import Path
from typing import Optional

import click

from .utils.logging import setup_logging
from .utils.validation import create_protein_from_pdb, validate_protein_sizes
from .pipeline.lite_pipeline import LitePipeline
from .pipeline.deepallo_compat_pipeline import DeepAlloCompatPipeline
from config.settings import AlloFlowSettings


@click.group()
@click.option('--config', '-c', type=click.Path(exists=True), help='Configuration file path')
@click.option('--log-level', default='INFO', help='Logging level')
@click.option('--log-file', type=click.Path(), help='Log file path')
@click.pass_context
def cli(ctx, config, log_level, log_file):
    """AlloFlow: Dual-mode computational framework for allosteric site prediction."""
    
    # Set up logging
    setup_logging(level=log_level, log_file=log_file)
    
    # Load configuration
    if config:
        settings = AlloFlowSettings.load_from_yaml(config)
    else:
        settings = AlloFlowSettings()
    
    # Store in context
    ctx.ensure_object(dict)
    ctx.obj['settings'] = settings


@cli.command()
@click.argument('protein_file', type=click.Path(exists=True))
@click.option('--output', '-o', type=click.Path(), help='Output file path')
@click.option('--mode', type=click.Choice(['lite', 'full', 'deepallo_compat']), default='lite', help='Pipeline mode')
@click.option('--n-conformers', type=int, help='Number of conformers to generate')
@click.pass_context
async def predict(ctx, protein_file, output, mode, n_conformers):
    """Predict allosteric sites for a protein structure."""
    
    settings = ctx.obj['settings']
    
    # Override mode if specified
    if mode:
        settings.mode = mode
    
    # Override conformer count if specified  
    if n_conformers:
        settings.n_conformers = n_conformers
    
    try:
        # Load protein
        click.echo(f"Loading protein from {protein_file}")
        protein = create_protein_from_pdb(protein_file)
        
        # Validate protein for pipeline mode
        proteins = validate_protein_sizes([protein], settings.mode.value)
        if not proteins:
            click.echo(f"Error: Protein not suitable for {settings.mode.value} mode", err=True)
            sys.exit(1)
        
        protein = proteins[0]
        
        # Create pipeline
        config = settings.dict()
        
        if settings.mode.value == "lite":
            pipeline = LitePipeline(config)
        elif settings.mode.value == "deepallo_compat":
            pipeline = DeepAlloCompatPipeline(config)
        else:
            click.echo("Full mode not yet implemented", err=True)
            sys.exit(1)
        
        # Validate configuration
        if not await pipeline.validate_configuration():
            click.echo("Error: Invalid pipeline configuration", err=True)
            sys.exit(1)
        
        # Run prediction
        click.echo(f"Running {settings.mode.value} mode prediction...")
        
        # Show performance estimate
        estimate = await pipeline.get_performance_estimate(protein)
        click.echo(f"Estimated runtime: {estimate['estimated_runtime_seconds']:.1f}s")
        
        result = await pipeline.predict(protein)
        
        # Display results
        click.echo(f"\nPrediction completed in {result.runtime_seconds:.1f}s")
        click.echo(f"Found {len(result.site_predictions)} allosteric sites")
        
        if result.site_predictions:
            click.echo("\nTop predictions:")
            top_sites = result.get_top_sites(5)
            for i, site in enumerate(top_sites, 1):
                click.echo(f"  {i}. Site {site.site_id}: {site.probability:.3f}")
        
        # Save results
        if output:
            output_path = Path(output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Convert to JSON-serializable format
            result_dict = {
                "protein_id": result.protein_id,
                "pipeline_mode": result.pipeline_mode,
                "runtime_seconds": result.runtime_seconds,
                "is_calibrated": result.is_calibrated,
                "calibration_metrics": result.calibration_metrics,
                "n_sites": len(result.site_predictions),
                "sites": [
                    {
                        "site_id": site.site_id,
                        "probability": site.probability,
                        "confidence_interval": site.confidence_interval,
                        "residue_ids": site.residue_ids,
                    }
                    for site in result.site_predictions
                ],
                "metadata": result.metadata,
            }
            
            with open(output_path, 'w') as f:
                json.dump(result_dict, f, indent=2)
            
            click.echo(f"Results saved to {output_path}")
        
        # Cleanup
        await pipeline.cleanup()
        
    except Exception as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.pass_context
def info(ctx):
    """Show AlloFlow information and configuration."""
    
    settings = ctx.obj['settings']
    
    click.echo("AlloFlow Configuration:")
    click.echo(f"  Mode: {settings.mode.value}")
    click.echo(f"  Max runtime: {settings.max_runtime}s")
    click.echo(f"  Ensemble engine: {settings.ensemble_engine}")
    click.echo(f"  Conformers: {settings.n_conformers}")
    click.echo(f"  Feature extractors: {', '.join(settings.feature_extractors)}")
    click.echo(f"  Prediction model: {settings.prediction_model}")
    click.echo(f"  Calibration required: {settings.calibration_required}")


@cli.command()
@click.argument('protein_file', type=click.Path(exists=True))
@click.pass_context
def validate(ctx, protein_file):
    """Validate protein structure file."""
    
    try:
        protein = create_protein_from_pdb(protein_file)
        
        click.echo(f"Protein validation successful:")
        click.echo(f"  PDB ID: {protein.pdb_id}")
        click.echo(f"  Sequence length: {len(protein.sequence)}")
        click.echo(f"  Structure atoms: {protein.structure.shape[0]}")
        click.echo(f"  Chain ID: {protein.chain_id}")
        
        # Check pipeline compatibility
        lite_compatible = 10 <= len(protein.sequence) <= 1000
        full_compatible = 10 <= len(protein.sequence) <= 2000
        
        click.echo(f"  Lite mode compatible: {lite_compatible}")
        click.echo(f"  Full mode compatible: {full_compatible}")
        
    except Exception as e:
        click.echo(f"Validation failed: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.argument('output_path', type=click.Path())
@click.option('--mode', type=click.Choice(['lite', 'full']), default='lite')
@click.pass_context
def generate_config(ctx, output_path, mode):
    """Generate configuration file template."""
    
    # Use appropriate template based on mode
    if mode == 'lite':
        template_path = Path(__file__).parent.parent / "config" / "lite_config.yaml"
    else:
        template_path = Path(__file__).parent.parent / "config" / "full_config.yaml"
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Copy template
    import shutil
    shutil.copy2(template_path, output_path)
    
    click.echo(f"Configuration template created: {output_path}")
    click.echo(f"Edit this file to customize your {mode} mode settings")


def main():
    """Main CLI entry point."""
    
    # Handle async commands
    def async_cli():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        
        # Patch click commands to be async-compatible
        original_predict = predict
        
        def sync_predict(*args, **kwargs):
            return loop.run_until_complete(original_predict(*args, **kwargs))
        
        predict.callback = sync_predict
        
        try:
            cli()
        finally:
            loop.close()
    
    async_cli()


if __name__ == "__main__":
    main()