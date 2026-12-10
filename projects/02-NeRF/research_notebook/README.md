# Research notebook

## Maintain a research notebook from Day 1.

For every important concept, experiment and decision, we'll maintain:
- What we learned.
- Important equations.
- Implementation decisions.
- Experimental configurations.
- Results and observations.
- Problems encountered.
- Research insights.

This will make writing the final paper substantially easier.

## Information and where it is recorded
What we learned	-> Markdown
Important equations ->	Markdown + LaTeX
Implementation decisions ->	Markdown
Experimental configurations ->	Markdown + experiment notebook
Results and observations ->	Notebook + Markdown summary
Problems encountered ->	Markdown
Research insights ->	Markdown

## Folder structure
- Fundmanetals folder: camera geometry and nerf fundamentals
- paper_analysis folder: original paper analysis and relevant paper/literature review
- implementation: experiments or implementation_decision execution
- experimentats: logs of experiment and analysis of research
- research_and_insights: observations and exploration 

# Template for concepts
- taking camera_geometry.md as an example :

# Camera Geometry

## 1. What we learned
[Explain the concept in your own words.]

## 2. Why it matters in NeRF
[Explain how NeRF uses this concept.]

## 3. Important mathematical equations
[Equations with explanations of every variable.]

## 4. Visual intuition
[Diagrams or illustrations.]

## 5. Implementation relevance
[How this translates into PyTorch.]

## 6. Problems and misconceptions
[Things that were confusing and how we resolved them.]

## 7. Research relevance
[How this concept relates to our sparse-view research.]

## 8. References
[Paper sections, documentation and other sources.]

# Template for experiments
- experiments should have reproducible record
- for ex:

# Experiment 001 — Baseline NeRF

## Objective
Reproduce the original NeRF baseline.

## Dataset
[Dataset name and scene]

## Configuration
- Number of training views:
- Image resolution:
- Network architecture:
- Positional encoding:
- Training iterations:
- Learning rate:
- Hardware:

## Results
- PSNR:
- SSIM:
- LPIPS:

## Observations
[What happened?]

## Problems encountered
[Errors, unexpected behavior, etc.]

## Conclusion
[What did we learn?]

## Next steps
[What should we investigate next?]



