# Worklog

## Goal

Present the modality-use research question, experimental variants, saved results, and new figures in the main README.

## Current instructions

- Match the centered AI-Bio-Hackathon header in the main README.
- Maintain one worklog at the repository root.

- Explain language, dataset, and model priors as the motivation for the remote sensing study.
- Build coordinated result plots and an experiment architecture figure in the AI-Bio visual style.
- Use the per-run metrics and actual training scripts to describe versions.

- Place the problem, remote sensing motivation, and approach paragraphs directly after the centered opening, followed by Experiment architecture and Results.

- Add centered project badges for data, splits, seed, models, fine-tuning, compute configuration, best classification, and licenses.

- Keep the header badges compact and limited to the most relevant project facts.

- Create a short experiment animation in the clean white, blue, orange, teal, and purple style of the AI-Bio clip, then embed a compact preview near the README opening.

- Retain the original 1280 × 720 media resolution and improve the readable size of the README animation.

- Remove the video and its caption and regeneration instructions from the README.

## Owners

- Codex owns the README layout and verification.

## Unfinished work

- [x] Publish and verify the centered main README opening.

- [x] Generate the result and architecture figures.
- [x] Publish and verify the revised README and source links.

- [x] Publish and verify the architecture section at the top of the README.

- [x] Publish and verify the introductory paragraphs before Experiment architecture.

- [x] Publish and verify the project badge rows.

- [x] Publish and verify the compact badge row.

- [x] Render and inspect the experiment animation and preview.
- [x] Publish and verify the README video embedding.

- [x] Replace and verify the full-resolution animation assets.

- [x] Replace the GIF embedding with the original MP4 URL and verify publication.
- [x] Attachment upload cancelled by the user's request to remove the video.

- [x] Publish and verify removal of README video references.

## Decisions

- Center the title and any opening subtitle, badges, or quick links. Preserve the wording and use the existing alignment for the remaining content.

- The active scripts define v1 without metadata, v2 with metadata, v3 with paired oversampling, and v4 with paired-only training. Input-removal ablations are evaluation conditions. The README will explain both performance gains and measured image contribution.
- Use white figure backgrounds, blue and orange model colors, pastel sensor inputs, and directly labelled values inspired by the AI-Bio figure sources.

- The user refined the opening order to put the three introductory paragraphs before the architecture. Retain the architecture as the first numbered figure.

- Use the A100 configuration recorded in the Slurm scripts for the HPC badge. Scope seed 42 to dataset construction, the best score to classification, and Apache 2.0 to the upstream EarthDial card.

- Replace the ten-badge layout with four short badges for data size, LoRA rank, GPU configuration, and code license, using one row without forced breaks.

- Use repository scores for the quantitative scenes and label the example question and answer as illustrative. The user approved Vercel rendering access after local execution failed.

- The first export downscaled the MP4 to 960 × 540 and GIF to 480 × 270. Remove spatial downscaling, retain the original 24 fps MP4, and use a full-resolution GIF with a 960 px README display width.

- GitHub converts uploaded video attachment URLs into inline players. Repository MP4 URLs render as links. The connected GitHub tools do not expose attachment upload, so use the original MP4 URL while the attachment URL is pending.

## State

The centered main README opening was published and verified on `master`. Only Markdown alignment was changed in the README.

Reviewed the current README, metrics, ablation summaries, training scripts, and AI-Bio style sources. Four coordinated SVG figures and their source data are prepared. Numerical aggregation, SVG structure, and README path checks passed. Published on master and verified by reading back all four figures, their data, and the README. Internal paths and README navigation anchors passed checks.

Experiment architecture now follows the centered opening and precedes the problem statement and results. Navigation and figure numbers follow the new order. Published and verified on master.

Verified on master that the header is followed by the problem, remote sensing motivation, approach, architecture, and results in that order.

Published and verified ten centered badges on master. Each badge links to its relevant section, configuration, or license source.

Published and verified four compact badges with no forced line breaks on master.

Rendered the 20-second animation and inspected one frame from each scene. The MP4 decodes successfully, and the GIF preview has 43 frames with a total duration of 20 seconds. Published and verified the MP4, 480 px GIF preview, renderer source, and README on master. The rendering sandbox is stopped.

Rendered and inspected the original 1280 × 720 output. The MP4 retains 24 fps and decodes successfully. The GIF is 1280 × 720 and lasts 20 seconds. Media transfer hashes match the rendered files. Published and verified the original-resolution MP4, full-resolution GIF, 960 px README display width, and renderer source on master. The rendering session is stopped.

Published and verified the original MP4 URL in place of the GIF. A GitHub attachment URL remains necessary for the native inline player.

The user requested video removal and said they want no more. Remove the README video references and end video work.

Published and verified the README with the video link, caption, and regeneration instructions removed.
