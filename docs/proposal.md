# ActiveLabel — Human-in-the-Loop Visual Learning

**Course:** PW26 – DSC02 DL_GenAI_120B  
**Project:** 10  
**Team:** Tarun Mikkilineni, Hitesh Venkat Sai M, Vijay Kumar Reddy M  
**Status:** Initial proposal (planned work, not measured results)  
**Requirements basis:** GenAI Projects DSC 120B Revised Product Requirements, Project 10, pp. 28–30.

## 1. Problem statement
Image classifiers require labeled examples, but manual annotation is costly and time-consuming. Randomly selecting images may spend limited annotation resources on redundant examples. ActiveLabel will investigate whether uncertainty and diversity-based selection improve classification performance per acquired label compared with random selection.

## 2. Intended users and objectives
The product targets small machine-learning teams, dataset annotators and students. Administrators configure datasets, budgets and training rounds; contributors review suggested labels; reviewers resolve disagreements. The objectives are to build a persistent annotation workspace, implement reproducible active learning, quantify label efficiency and examine failure cases rather than assume active learning always wins.

## 3. Functional requirements
- Initialize a small labeled seed pool and train a compact Fashion-MNIST CNN.
- Provide a dataset dashboard, class definitions and versioned guidelines, gallery, contributor accounts and labeling queue.
- Rank unlabeled images using random, entropy and diversity-assisted selection without exposing hidden labels.
- Support accept, correct and skip actions, independent annotations, disagreement resolution and a separate simulated oracle mode.
- Update the classifier after each resolved batch; show learning curves against a fixed evaluation split.
- Enforce labeling budgets; record annotation effort, audit history, class balance, confusion matrices and per-class errors.
- Preserve historical predictions and compare improved or harmed cases between checkpoints; export annotations and experiment results.
- Validate inputs, retain state across restarts, and recover from interrupted training without losing labels or publishing incomplete checkpoints.

## 4. Non-functional requirements
Use CPU-friendly training, deterministic seeds and versioned split definitions, parameters, checkpoints, guidelines and annotations. Preserve permissions and immutable audit events; resolve conflicts explicitly rather than overwriting labels. Support rollback to a consistent model/annotation snapshot while retaining history. Keep hidden pool labels in an isolated oracle and final test labels outside development and selection. Provide Windows-compatible local setup, pinned dependencies, sample configuration without secrets, automated tests and documented compute/effort costs. Report uncertainty limitations and trade-offs.

## 5. Dataset and license review
Fashion-MNIST: https://github.com/zalandoresearch/fashion-mnist . It contains 60,000 training and 10,000 test grayscale images (28 × 28, ten classes). Proposed split: 55,000 training-pool images (including a 500-image seed) and 5,000 validation images from the official training set; retain the official 10,000 test images for frozen final evaluation. Use true pool labels only through the controlled oracle, including seed acquisition. Validation labels are separate from the oracle and never enter training. The official repository publishes the MIT License (copyright 2017 Zalando SE): https://github.com/zalandoresearch/fashion-mnist/blob/master/LICENSE . Academic use, modification and redistribution are permitted subject to retaining the copyright and permission notices. Access the dataset through TensorFlow/Keras; retain attribution and use a download utility rather than committing dataset copies.

## 6. Architecture and technology
Python, TensorFlow/Keras (compact CNN), NumPy, pandas, scikit-learn, Streamlit, SQLite, Plotly, pytest and Git/GitHub. Use Streamlit as the local web UI and Python modules as the service layer. Store password hashes and enforce roles in service functions; no plaintext passwords. SQLite stores users, annotations, budgets, split and checkpoint metadata and audit events. Checkpoint files and versioned predictions are stored locally.

```mermaid
flowchart TD
  U[Annotator / administrator] --> UI[Streamlit workspace]
  UI --> S[Python services and permission checks]
  S <--> DB[(SQLite audit and project state)]
  S --> Q[Selection engine]
  P[Unlabeled images] --> Q
  M[Versioned CNN] --> Q
  Q --> R[Review queue]
  R --> H[Human review or isolated oracle]
  H --> A[Resolved labels and budget ledger]
  A --> T[CPU training]
  T --> M
  T --> V[Validation analytics]
  V --> UI
  M --> E[Frozen final evaluator]
  F[Held-out final test set] --> E
  E --> O[Final evaluation report]
```

## 7. Methodology and baseline
Train a small CNN with convolution, pooling and a ten-class softmax output. Compare (1) uniform random selection, (2) highest predictive entropy, H = -sum(p log p), and (3) diversity-assisted selection using CNN embeddings and seeded clustering to reduce redundant samples (cluster eligible embeddings into up to the acquisition batch size using MiniBatchKMeans; choose the nearest eligible image to each centroid, with deterministic tie-breaking and a unique-ID fallback for empty clusters). Acquire labels in batches, move only resolved items into the labeled pool and retrain from a reproducible initialization using identical training rules across strategies. Store model versions and predictions. Human mode records individual annotation attempts and consensus; simulation mode returns true labels only for requested IDs. Skips do not become training labels. Track both unique acquired labels and total annotation attempts, including repeated reviews. The 5,000-label cap includes the 500 seed labels; enforce a separate configurable annotation-attempt budget in human mode, counting skips and repeated reviews as effort. Reject invalid class IDs, duplicate submissions and unauthorized actions with actionable messages. Score the pool using images and model outputs only; the oracle exposes labels solely for selected IDs.

## 8. Evaluation plan
Proposed seeds: 42, 123, 2026; 500 initial labels, batches of 250, maximum 5,000 total acquired labels (including the seed). Run all three strategies for each seed (nine trajectories), matching initial pools, budgets and training settings within each seed. Use validation for development; freeze configurations and evaluate saved checkpoints on the official test set without subsequent tuning. Report mean and standard deviation of accuracy and macro-F1 across seeds at identical label counts, accuracy and macro-F1 per acquired label (score divided by total unique acquired labels), learning curves, area under the budget curve, labels needed to reach a predeclared accuracy target (80%, or report not reached), selection/training runtime and annotation effort. Compare label savings at matched accuracy where possible. Report negative or inconclusive results and all observed failures and performance/cost trade-offs. Random selection is the meaningful baseline; uncertainty and diversity are candidate improved pipelines, not assumed improvements. Compare their held-out results against random selection and evaluate a concrete product-design improvement (for example, clearer class guidelines or a safer disagreement workflow) using independently reviewed usability cases before and after the change. Report measured benefit or lack thereof; do not claim improvement without evidence. The final test evaluator will be run only after model and policy settings are frozen; no test-driven tuning.

Use a controlled 100-image subset for two independent human annotations; report raw agreement and Cohen's kappa. Compare clean labels, seeded 10% label corruption on a controlled acquired subset, and corrected labels under matched conditions. Examine per-class errors, uncertainty calibration limitations and examples improved or harmed after updates. Record actual CPU time, RAM and checkpoint size; no paid API calls are planned. Conduct usability review with at least three external users where practical; log difficulties, reproduce defects and implement an improvement or justify not changing the design.

## 9. Five end-to-end acceptance journeys
| Journey | Reproducible input | Expected measurable outcome |
|---|---|---|
| Dataset setup | Fixed seed and standard dataset | Exactly 500 seed labels, disjoint splits, saved configuration and gallery |
| Label and update | Queue of 250 images, scripted oracle labels and human accept/correct/skip fixture | Only resolved labels enter training; budget counts reconcile; a new checkpoint and validation metrics appear |
| Disagreement | Two accounts submit conflicting labels for a fixed image | Both records persist; unauthorized resolution is blocked; reviewer decision is versioned |
| Compare and export | Saved runs for all three policies | Learning curves and class metrics match stored results; CSV export has correct IDs and counts |
| Failure and recovery | Inject training exception after committing a batch, then restart | No labels lost or double counted; prior checkpoint remains active; retry creates one valid new checkpoint; rollback restores consistent state |

Automate core tests for splits, leakage, sampling uniqueness, budgets, permissions, conflicts, exports and checkpoint recovery. Save test fixtures and outcomes. Execute all five journeys after integration, recording inputs, expected versus actual outcomes, pass/fail status and issue links. Demonstrate dataset setup, a label batch, model update, disagreement resolution, learning curves and export in the final demo.

## 10. Milestones (proposed six-week schedule)
| Week | Deliverable |
|---|---|
| 1 | Proposal, repository, environment and dataset setup |
| 2 | Baseline CNN, split tests, feasibility and v0.1 release |
| 3 | Three selection strategies, oracle and retraining loop |
| 4 | Accounts, annotation UI, persistence, budget and disagreement; integrated workflow (including basic learning curves and export); v0.2 integrated release |
| 5 | Analytics, export, rollback, seeded experiments and usability review |
| 6 | Acceptance tests, final frozen evaluation, fixes, documentation, v1.0 and presentation rehearsal |

## 11. Team responsibilities
Proposed role allocation (subject to team confirmation):

Tarun Mikkilineni: dataset isolation, CNN, selection algorithms and training tests. Hitesh Venkat Sai M: SQLite, accounts, permission checks, annotation history, budget and recovery tests. Vijay Kumar Reddy M: Streamlit interface, dashboards, experiment runner, export and integration/usability tests. All members review one another's code, run experiments, contribute meaningful commits and learn the entire architecture.

## 12. Risks and mitigation
| Risk | Mitigation |
|---|---|
| Slow CPU training | Compact CNN, pilot timing, bounded epochs and saved checkpoints; adjust budget before freezing evaluation |
| Label leakage | Isolated oracle, disjoint split tests and frozen final evaluator |
| Active selection underperforms | Fair baseline, multiple seeds, error analysis and transparent reporting |
| Noisy labels or disagreements | Independent review, versioned resolution and correction experiments |
| Interrupted training | Transactional label commits, atomic checkpoint publication and retry tests |
| Limited time and beginner experience | Python-only stack, weekly milestones, pair programming and prioritize mandatory features |

## 13. GitHub and deliverables
Commit this proposal first at docs/proposal.md. Maintain dated PROGRESS.md at least weekly with completed work, actual individual contributors, experiments and results, design changes, obstacles, fixes and issue/commit links. Do not reconstruct history in the final week. Maintain a prioritized backlog with acceptance criteria, dated issue/PR links and actual individual technical contributions. Push meaningful working changes incrementally as data preparation, baseline, AI components, interface, tests and evaluation are developed. Keep README.md, architecture/data-flow diagrams, installation and test instructions, sample configuration and changelog current. Tag v0.1, v0.2 and v1.0 with reproducible demonstrations and release notes. Do not commit API keys, secrets, private data or restricted dataset copies. Do not replace incremental commits with a single final upload. Deliver the working application, tests, evaluation report, cost assumptions, limitations, demo and next-version roadmap. The final README will include final metrics, installation and demo instructions, tests and known limitations. All three members must be able to explain the full system. Present during the course presentation period; confirm exact dates with the lecturer.

## 14. Expected outcome
A reproducible, CPU-friendly annotation product that demonstrates human review, active sample selection, model updates and label-efficiency evaluation. Improved accuracy per label is a hypothesis, not a guaranteed outcome.


## 15. Computational and financial budget
One available Windows 11 laptop has six CPU cores, eight logical processors, 1.20 GHz base frequency, 8 GB DDR4 RAM, Intel UHD integrated graphics and NVMe SSD. Exact CPU model and free disk space remain unconfirmed. At inspection only 1 GB RAM was available; close unnecessary applications and run experiments sequentially. Target 10 GB free storage (not yet verified). Use a compact CPU CNN, initially five epochs per fit and training batch size 32. Nine trajectories with 18 acquisition rounds plus initial training require 171 model fits. At an assumed three minutes per fit, training alone would take 8.55 hours; at ten minutes, 28.5 hours. These are estimates, not benchmarks. Measure runtime and peak RAM during feasibility, then freeze a fair configuration before final evaluation. Use smaller inference batches, compact embeddings and reduced model complexity if needed; a teammate's machine or optional Colab may be used for experiments. Local CPU execution remains the product target. Additional software and API budget: zero; electricity, internet and optional hosting excluded.

## 16. Initial prioritized feature backlog
P0 = required; P1 = desirable. All items are planned, not completed. Owners and weeks are provisional. Create dated GitHub issues and link actual contributions during development.

| ID | Feature | Priority | Owner | Week | Acceptance criterion |
|---|---|---|---|---|---|
| BL01 | Dataset and splits | P0 | Tarun | 1 | 500 seed labels; disjoint splits and isolated oracle |
| BL02 | Baseline CNN | P0 | Tarun | 2 | Reproducible checkpoint and validation metrics |
| BL03 | Three selection policies | P0 | Tarun | 3 | Unique eligible IDs, reproducible scores and selections |
| BL04 | Database and accounts | P0 | Hitesh | 3 | Persistent records; unauthorized actions blocked |
| BL05 | Annotation and disagreement | P0 | Hitesh | 4 | Accept/correct/skip; preserve conflicts and resolution |
| BL06 | Budget and audit | P0 | Hitesh | 4 | No budget overruns; versioned audit records |
| BL07 | Dashboard, gallery and guidelines | P0 | Vijay | 3 | Show counts, class definitions and review queue |
| BL08 | Annotation UI and retraining | P0 | All | 4 | Resolved batch produces new checkpoint and metrics |
| BL09 | Analytics and prediction history | P0 | Vijay | 5 | Curves, class balance, errors and improved/harmed examples |
| BL10 | Export | P0 | Vijay | 5 | CSV IDs and counts match stored records |
| BL11 | Recovery and rollback | P0 | Hitesh | 5 | Interrupted training preserves labels and previous checkpoint |
| BL12 | Seeded experiments and noise study | P0 | All | 5–6 | Nine trajectories, agreement and correction results |
| BL13 | Acceptance and usability tests | P0 | All | 6 | Five journeys tested; external feedback recorded where practical |
| BL14 | Documentation and releases | P0 | All | 1–6 | Weekly progress, reproducible setup and three tagged milestones |
| BL15 | Advanced gallery filters | P1 | Vijay | 6 | Filter images by class and confidence |
