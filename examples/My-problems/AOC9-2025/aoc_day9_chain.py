#!/usr/bin/env python3
"""
AoC Day 9 "Movie Theater" - ReAct Image Analysis Chain

Find the largest rectangle using any two red tiles as opposite corners.

Architecture:
- ReAct pattern: THINK → DO → OBSERVE for each step
- Chained workflow: parse → analyze → visualize → enhance → annotate → package
- Self-documenting via argparse with detailed --help

Usage:
    python aoc_day9_chain.py --help
    python aoc_day9_chain.py --input puzzle_input.txt --parse --analyze
    python aoc_day9_chain.py --input puzzle_input.txt --all --out /home/ubuntu/screenshots/

Examples:
    # Just compute the answer
    python aoc_day9_chain.py --input input.txt --parse --analyze

    # Full workflow with visualization
    python aoc_day9_chain.py --input input.txt --all --out results/

    # Compare top candidates
    python aoc_day9_chain.py --input input.txt --all --compare-top 5
"""

import sys
import json
import argparse
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional, Tuple
from itertools import combinations
import hashlib


@dataclass
class Coordinate:
    """A red tile coordinate"""
    x: int
    y: int
    
    def __hash__(self):
        return hash((self.x, self.y))
    
    def __eq__(self, other):
        return self.x == other.x and self.y == other.y


@dataclass
class Rectangle:
    """A rectangle defined by two opposite corners"""
    corner1: Coordinate
    corner2: Coordinate
    area: int
    width: int
    height: int
    
    @classmethod
    def from_corners(cls, c1: Coordinate, c2: Coordinate) -> 'Rectangle':
        width = abs(c2.x - c1.x)
        height = abs(c2.y - c1.y)
        area = width * height
        return cls(c1, c2, area, width, height)


@dataclass
class Context:
    """Carries state through the ReAct pipeline"""
    input_file: Optional[Path] = None
    output_dir: Optional[Path] = None
    
    coordinates: List[Coordinate] = field(default_factory=list)
    bounds: Dict[str, int] = field(default_factory=dict)
    
    rectangles: List[Rectangle] = field(default_factory=list)
    largest_rectangle: Optional[Rectangle] = None
    top_candidates: List[Rectangle] = field(default_factory=list)
    
    artifacts: List[Dict[str, Any]] = field(default_factory=list)
    trace: List[Dict[str, str]] = field(default_factory=list)
    decisions: List[str] = field(default_factory=list)
    
    scale_factor: float = 1.0
    explain: bool = False
    
    def log_trace(self, phase: str, content: str):
        """Log a trace entry"""
        self.trace.append({"phase": phase, "content": content})
        if self.explain:
            print(f"[{phase.upper()}] {content}")
    
    def decide(self, decision: str):
        """Record a decision"""
        self.decisions.append(decision)
        self.log_trace("DECIDE", decision)
    
    def add_artifact(self, name: str, path: Path, description: str, artifact_type: str = "image"):
        """Register a generated artifact"""
        self.artifacts.append({
            "name": name,
            "path": str(path),
            "description": description,
            "type": artifact_type
        })


def parse_coordinates(ctx: Context) -> None:
    """
    PARSE: Load coordinates from input file, compute grid bounds.
    
    THINK: Need to parse x,y coordinate pairs from the input file.
           Each line contains one coordinate in "x,y" format.
    """
    ctx.log_trace("THINK", "Parsing coordinate pairs from input file to build red tile list")
    
    if not ctx.input_file or not ctx.input_file.exists():
        ctx.log_trace("ERROR", f"Input file not found: {ctx.input_file}")
        return
    
    ctx.log_trace("DO", f"Reading coordinates from {ctx.input_file}")
    
    coords = []
    with open(ctx.input_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line and ',' in line:
                parts = line.split(',')
                if len(parts) == 2:
                    try:
                        x, y = int(parts[0]), int(parts[1])
                        coords.append(Coordinate(x, y))
                    except ValueError:
                        continue
    
    ctx.coordinates = coords
    
    if coords:
        xs = [c.x for c in coords]
        ys = [c.y for c in coords]
        ctx.bounds = {
            "min_x": min(xs),
            "max_x": max(xs),
            "min_y": min(ys),
            "max_y": max(ys),
            "width": max(xs) - min(xs),
            "height": max(ys) - min(ys)
        }
    
    ctx.log_trace("OBSERVE", f"Parsed {len(coords)} coordinates. Bounds: x=[{ctx.bounds.get('min_x', 0)}, {ctx.bounds.get('max_x', 0)}], y=[{ctx.bounds.get('min_y', 0)}, {ctx.bounds.get('max_y', 0)}]")


def analyze_rectangles(ctx: Context, top_n: int = 10) -> None:
    """
    ANALYZE: Calculate all pairwise rectangle areas, track candidates.
    
    THINK: For each pair of red tiles, compute the rectangle area
           where they serve as opposite corners. Track the largest.
    """
    ctx.log_trace("THINK", f"Computing rectangle areas for all {len(ctx.coordinates)} choose 2 = {len(ctx.coordinates) * (len(ctx.coordinates) - 1) // 2} pairs")
    
    if len(ctx.coordinates) < 2:
        ctx.log_trace("ERROR", "Need at least 2 coordinates to form rectangles")
        return
    
    ctx.log_trace("DO", "Calculating all pairwise rectangle areas...")
    
    max_area = 0
    max_rect = None
    all_rects = []
    
    for c1, c2 in combinations(ctx.coordinates, 2):
        rect = Rectangle.from_corners(c1, c2)
        all_rects.append(rect)
        
        if rect.area > max_area:
            max_area = rect.area
            max_rect = rect
    
    all_rects.sort(key=lambda r: r.area, reverse=True)
    ctx.rectangles = all_rects
    ctx.largest_rectangle = max_rect
    ctx.top_candidates = all_rects[:top_n]
    
    ctx.decide(f"Largest rectangle area: {max_area}")
    
    ctx.log_trace("OBSERVE", f"Analyzed {len(all_rects)} rectangles. Maximum area: {max_area} (width={max_rect.width}, height={max_rect.height})")


def visualize_grid(ctx: Context) -> None:
    """
    VISUALIZE: Generate grid image with red tiles marked.
    
    THINK: Create a visual representation of the coordinate grid
           with red tiles highlighted. Auto-scale if grid is sparse.
    """
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        ctx.log_trace("ERROR", "PIL not available for visualization")
        return
    
    if not ctx.output_dir:
        ctx.log_trace("SKIP", "No output directory specified, skipping visualization")
        return
    
    ctx.log_trace("THINK", "Generating grid visualization with red tiles marked")
    
    bounds = ctx.bounds
    grid_width = bounds["width"]
    grid_height = bounds["height"]
    
    max_img_size = 2000
    scale = min(max_img_size / grid_width, max_img_size / grid_height, 1.0)
    
    if scale < 0.01:
        scale = max_img_size / max(grid_width, grid_height)
        ctx.decide(f"Grid is very large ({grid_width}x{grid_height}), scaling down by {1/scale:.0f}x")
    
    ctx.scale_factor = scale
    
    img_width = max(int(grid_width * scale) + 20, 100)
    img_height = max(int(grid_height * scale) + 20, 100)
    
    ctx.log_trace("DO", f"Creating {img_width}x{img_height} image (scale={scale:.6f})")
    
    img = Image.new('RGB', (img_width, img_height), color='white')
    draw = ImageDraw.Draw(img)
    
    min_x, min_y = bounds["min_x"], bounds["min_y"]
    
    dot_size = max(1, int(3 * scale))
    for coord in ctx.coordinates:
        px = int((coord.x - min_x) * scale) + 10
        py = int((coord.y - min_y) * scale) + 10
        draw.ellipse([px - dot_size, py - dot_size, px + dot_size, py + dot_size], fill='red')
    
    output_path = ctx.output_dir / "grid_visualization.png"
    img.save(output_path)
    ctx.add_artifact("grid", output_path, "Grid with red tiles marked", "image")
    
    ctx.log_trace("OBSERVE", f"Grid visualization saved to {output_path}")


def enhance_visualization(ctx: Context) -> None:
    """
    ENHANCE: If grid is sparse, apply scaling for better visibility.
    
    THINK: Check if the visualization needs enhancement based on
           coordinate density and grid size.
    """
    try:
        from PIL import Image, ImageEnhance
    except ImportError:
        ctx.log_trace("ERROR", "PIL not available for enhancement")
        return
    
    if not ctx.output_dir:
        return
    
    grid_path = ctx.output_dir / "grid_visualization.png"
    if not grid_path.exists():
        return
    
    ctx.log_trace("THINK", "Checking if visualization needs enhancement")
    
    num_coords = len(ctx.coordinates)
    grid_area = ctx.bounds["width"] * ctx.bounds["height"]
    density = num_coords / grid_area if grid_area > 0 else 0
    
    if density < 1e-6:
        ctx.decide(f"Grid is sparse (density={density:.2e}), applying contrast enhancement")
        ctx.log_trace("DO", "Applying contrast enhancement to improve visibility")
        
        img = Image.open(grid_path)
        enhancer = ImageEnhance.Contrast(img)
        img_enhanced = enhancer.enhance(1.5)
        
        enhanced_path = ctx.output_dir / "grid_enhanced.png"
        img_enhanced.save(enhanced_path)
        ctx.add_artifact("grid_enhanced", enhanced_path, "Enhanced grid visualization", "image")
        
        ctx.log_trace("OBSERVE", f"Enhanced visualization saved to {enhanced_path}")
    else:
        ctx.log_trace("OBSERVE", f"Grid density ({density:.2e}) is acceptable, no enhancement needed")


def annotate_rectangle(ctx: Context) -> None:
    """
    ANNOTATE: Draw the largest rectangle, label corners and area.
    
    THINK: Overlay the largest rectangle on the grid visualization
           with corner labels and area annotation.
    """
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        ctx.log_trace("ERROR", "PIL not available for annotation")
        return
    
    if not ctx.output_dir or not ctx.largest_rectangle:
        return
    
    grid_path = ctx.output_dir / "grid_visualization.png"
    if not grid_path.exists():
        return
    
    ctx.log_trace("THINK", "Annotating grid with largest rectangle overlay")
    
    rect = ctx.largest_rectangle
    bounds = ctx.bounds
    scale = ctx.scale_factor
    min_x, min_y = bounds["min_x"], bounds["min_y"]
    
    ctx.log_trace("DO", f"Drawing rectangle with area {rect.area}")
    
    img = Image.open(grid_path)
    draw = ImageDraw.Draw(img)
    
    px1 = int((rect.corner1.x - min_x) * scale) + 10
    py1 = int((rect.corner1.y - min_y) * scale) + 10
    px2 = int((rect.corner2.x - min_x) * scale) + 10
    py2 = int((rect.corner2.y - min_y) * scale) + 10
    
    # Sort coordinates for PIL rectangle (requires x0 <= x1, y0 <= y1)
    x1, x2 = min(px1, px2), max(px1, px2)
    y1, y2 = min(py1, py2), max(py1, py2)
    
    draw.rectangle([x1, y1, x2, y2], outline='blue', width=2)
    
    corner_size = max(3, int(5 * scale))
    # Draw corner markers at original pixel positions
    draw.ellipse([px1 - corner_size, py1 - corner_size, px1 + corner_size, py1 + corner_size], fill='green', outline='darkgreen')
    draw.ellipse([px2 - corner_size, py2 - corner_size, px2 + corner_size, py2 + corner_size], fill='green', outline='darkgreen')
    
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 12)
    except (OSError, IOError):
        font = ImageFont.load_default()
    
    label = f"Area: {rect.area:,}"
    mid_x = (x1 + x2) // 2
    mid_y = (y1 + y2) // 2
    draw.text((mid_x, mid_y), label, fill='blue', font=font)
    
    # Label corners at their original positions
    draw.text((px1, py1 - 15), f"({rect.corner1.x}, {rect.corner1.y})", fill='darkgreen', font=font)
    draw.text((px2, py2 + 5), f"({rect.corner2.x}, {rect.corner2.y})", fill='darkgreen', font=font)
    
    annotated_path = ctx.output_dir / "grid_annotated.png"
    img.save(annotated_path)
    ctx.add_artifact("annotated", annotated_path, "Grid with largest rectangle annotated", "image")
    
    ctx.log_trace("OBSERVE", f"Annotated visualization saved to {annotated_path}")


def compare_candidates(ctx: Context, top_n: int = 5) -> None:
    """
    COMPARE: Compare multiple top rectangle candidates.
    
    THINK: Generate a comparison of the top N largest rectangles
           to verify the solution and show alternatives.
    """
    if not ctx.top_candidates:
        return
    
    ctx.log_trace("THINK", f"Comparing top {top_n} rectangle candidates")
    
    ctx.log_trace("DO", "Generating candidate comparison")
    
    comparison = []
    for i, rect in enumerate(ctx.top_candidates[:top_n]):
        comparison.append({
            "rank": i + 1,
            "area": rect.area,
            "width": rect.width,
            "height": rect.height,
            "corner1": {"x": rect.corner1.x, "y": rect.corner1.y},
            "corner2": {"x": rect.corner2.x, "y": rect.corner2.y}
        })
    
    if ctx.output_dir:
        comparison_path = ctx.output_dir / "candidates_comparison.json"
        with open(comparison_path, 'w') as f:
            json.dump(comparison, f, indent=2)
        ctx.add_artifact("comparison", comparison_path, "Top rectangle candidates comparison", "json")
    
    ctx.log_trace("OBSERVE", f"Top {len(comparison)} candidates: " + ", ".join([f"#{c['rank']}: {c['area']:,}" for c in comparison]))


def package_results(ctx: Context) -> None:
    """
    PACKAGE: Save all outputs and generate summary report.
    
    THINK: Create a comprehensive summary of the analysis
           including the answer, artifacts, and trace log.
    """
    if not ctx.output_dir:
        return
    
    ctx.log_trace("THINK", "Packaging results and generating summary report")
    
    ctx.log_trace("DO", "Writing summary report")
    
    summary = {
        "answer": ctx.largest_rectangle.area if ctx.largest_rectangle else None,
        "input_file": str(ctx.input_file) if ctx.input_file else None,
        "num_coordinates": len(ctx.coordinates),
        "bounds": ctx.bounds,
        "largest_rectangle": {
            "area": ctx.largest_rectangle.area,
            "width": ctx.largest_rectangle.width,
            "height": ctx.largest_rectangle.height,
            "corner1": {"x": ctx.largest_rectangle.corner1.x, "y": ctx.largest_rectangle.corner1.y},
            "corner2": {"x": ctx.largest_rectangle.corner2.x, "y": ctx.largest_rectangle.corner2.y}
        } if ctx.largest_rectangle else None,
        "artifacts": ctx.artifacts,
        "decisions": ctx.decisions,
        "trace": ctx.trace
    }
    
    summary_path = ctx.output_dir / "analysis_summary.json"
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    ctx.add_artifact("summary", summary_path, "Complete analysis summary", "json")
    
    checksum = hashlib.sha256(json.dumps(summary, sort_keys=True).encode()).hexdigest()[:16]
    
    ctx.log_trace("OBSERVE", f"Results packaged to {ctx.output_dir}. Checksum: {checksum}")


def print_answer(ctx: Context) -> None:
    """Print the final answer prominently"""
    if ctx.largest_rectangle:
        rect = ctx.largest_rectangle
        print("\n" + "=" * 60)
        print("AoC Day 9 'Movie Theater' - SOLUTION")
        print("=" * 60)
        print(f"\nMAXIMUM RECTANGLE AREA: {rect.area:,}")
        print(f"\nDetails:")
        print(f"  Width:   {rect.width:,}")
        print(f"  Height:  {rect.height:,}")
        print(f"  Corner 1: ({rect.corner1.x}, {rect.corner1.y})")
        print(f"  Corner 2: ({rect.corner2.x}, {rect.corner2.y})")
        print(f"\nInput: {len(ctx.coordinates)} red tile coordinates")
        print(f"Grid bounds: x=[{ctx.bounds['min_x']}, {ctx.bounds['max_x']}], y=[{ctx.bounds['min_y']}, {ctx.bounds['max_y']}]")
        print("=" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="""
AoC Day 9 "Movie Theater" - ReAct Image Analysis Chain

Find the largest rectangle using any two red tiles as opposite corners.
Uses a ReAct (Reasoning + Acting) workflow pattern with chained analysis steps.

WORKFLOW STAGES:
  --parse      Load coordinates from input file, compute grid bounds
  --analyze    Calculate all pairwise rectangle areas, find maximum
  --visualize  Generate grid image with red tiles marked
  --enhance    Apply scaling/contrast if grid is sparse
  --annotate   Draw largest rectangle with corner labels and area
  --compare    Compare top N rectangle candidates
  --package    Save outputs and generate summary report

EXAMPLES:
  # Quick answer only:
  python aoc_day9_chain.py --input puzzle.txt --parse --analyze

  # Full workflow with visualization:
  python aoc_day9_chain.py --input puzzle.txt --all --out /home/ubuntu/screenshots/

  # With verbose trace output:
  python aoc_day9_chain.py --input puzzle.txt --all --explain

  # Compare top 10 candidates:
  python aoc_day9_chain.py --input puzzle.txt --all --compare-top 10
        """,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument('--input', '-i', type=Path, required=True,
                        help='Input file with coordinates (one "x,y" per line)')
    parser.add_argument('--out', '-o', type=Path, default=None,
                        help='Output directory for artifacts (default: none, print only)')
    
    parser.add_argument('--parse', action='store_true',
                        help='Stage 1: Parse coordinates and compute bounds')
    parser.add_argument('--analyze', action='store_true',
                        help='Stage 2: Calculate all rectangle areas, find maximum')
    parser.add_argument('--visualize', action='store_true',
                        help='Stage 3: Generate grid visualization')
    parser.add_argument('--enhance', action='store_true',
                        help='Stage 4: Enhance visualization if sparse')
    parser.add_argument('--annotate', action='store_true',
                        help='Stage 5: Annotate with largest rectangle')
    parser.add_argument('--compare', action='store_true',
                        help='Stage 6: Compare top candidates')
    parser.add_argument('--package', action='store_true',
                        help='Stage 7: Package results and summary')
    
    parser.add_argument('--all', '-a', action='store_true',
                        help='Run all stages (equivalent to --parse --analyze --visualize --enhance --annotate --compare --package)')
    
    parser.add_argument('--compare-top', type=int, default=5,
                        help='Number of top candidates to compare (default: 5)')
    parser.add_argument('--explain', '-e', action='store_true',
                        help='Print verbose THINK/DO/OBSERVE trace')
    
    args = parser.parse_args()
    
    if args.all:
        args.parse = args.analyze = args.visualize = args.enhance = True
        args.annotate = args.compare = args.package = True
    
    if not any([args.parse, args.analyze, args.visualize, args.enhance, 
                args.annotate, args.compare, args.package]):
        parser.print_help()
        print("\nError: No stages specified. Use --parse --analyze for quick answer, or --all for full workflow.")
        sys.exit(1)
    
    ctx = Context(
        input_file=args.input,
        output_dir=args.out,
        explain=args.explain
    )
    
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
    
    if args.parse:
        parse_coordinates(ctx)
    
    if args.analyze:
        if not ctx.coordinates:
            parse_coordinates(ctx)
        analyze_rectangles(ctx, top_n=args.compare_top)
    
    if args.visualize:
        visualize_grid(ctx)
    
    if args.enhance:
        enhance_visualization(ctx)
    
    if args.annotate:
        annotate_rectangle(ctx)
    
    if args.compare:
        compare_candidates(ctx, top_n=args.compare_top)
    
    if args.package:
        package_results(ctx)
    
    print_answer(ctx)
    
    if ctx.artifacts and args.out:
        print("Generated artifacts:")
        for artifact in ctx.artifacts:
            print(f"  - {artifact['name']}: {artifact['path']}")


if __name__ == "__main__":
    main()
