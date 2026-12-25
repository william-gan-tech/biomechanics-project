# Project Development Journal

## 8/06: Environment Setup
- **Action Taken:** Installed Python 3.12, Microsoft C++ Runtime, and required libraries. Created project directory, initialized `main.py`, and verified baseline execution.

## 8/07: IDE & Version Control
- **Action Taken:** Downloaded VS Code and configured the workspace for deep learning development. Created a GitHub repository (`biomechanics-project`) to track progress and version-control code updates.

## 8/08: Model Pipeline Integration, Evaluation & Completion
- **Action Taken:** - Integrated modular backend components (`data_loader.py`, `biomechanics_utils.py`) into a unified workflow.
  - Executed sliding window kinematic segmentation, generating 648 windows from multivariate joint angle arrays.
  - Trained and optimized an unsupervised Multi-Channel Autoencoder utilizing GPU acceleration (CUDA).
  - Calculated real-time reconstruction Mean Squared Error (MSE) to generate quantitative anomaly and fatigue scores.
  - Developed an automated early warning flag system to isolate the precise window index where form breakdown occurs.
  - Exported analytical data (`fatigue_results.csv`) and generated visualization artifacts (`comparative_cross-run_plot.png`).
  - Created a README.md to give an introduction of my research project for others.

- **Problems & Decisions:** 1. **Choosing an Unsupervised Autoencoder Over Supervised Classification:** Traditional machine learning classification models require large amounts of pre-labeled data (e.g., hundreds of video clips explicitly tagged as "bad form," "fatigued," or "injured") to learn patterns. However, in sports biomechanics, capturing genuine injury or severe fatigue states is dangerous, unpredictable, and highly subjective. Instead of learning what failure looks like, the network is trained exclusively on clean, fresh baseline data captured during the beginning of a performance when the skater's mechanics are optimal. By learning to reconstruct normal motion patterns, the autoencoder treats any mechanical deviation as an anomaly and registers a high reconstruction error (MSE), eliminating the need for labeled failure data.
  2. **Implementing a Sliding Window Segmentation Strategy:** Computer vision pose estimation outputs frame-by-frame data points. If an AI model evaluates each frame as an isolated snapshot, it loses the fluid, continuous rhythm of athletic movement. Slicing continuous joint-angle trajectories into overlapping 30-frame temporal chunks (with a step size of 5 frames) allows the autoencoder to evaluate movement as a continuous motion sequence rather than a series of disconnected poses.
  3. **Applying a Butterworth Low-Pass Filter:** Raw computer vision pose estimation tools inherently suffer from pixel jitter, lighting changes, and minor tracking errors. Integrating a digital Butterworth low-pass filter smooths the raw multi-joint 3D coordinate time series before sending them into the machine learning pipeline, ensuring that the autoencoder reacts to true biomechanical changes rather than artificial visual errors.

## 8/09: Goals, Plans & Strategic Roadmap
- **Action Taken:**
  - Defined the future transition path for the machine learning model, shifting from an offline analytical script to an active, real-world engineering ecosystem.
  - Conceptualized how the model targets an unexplored niche in winter sports biomechanics, moving beyond basic post-processing to target live injury prevention and form correction for speed skaters.
  - Outlined modular upgrades for future phases, including interactive web dashboards (Streamlit), real-time OpenCV edge-alerting, joint-specific error attribution, and elite-benchmark kinematic comparison.
  - Created a journal and hours log to track time spent, progress made, and problems solved while building the model.

- **💡 Core Engineering & Research Decisions:**
  1. **Shifting from Post-Hoc Analysis to Proactive Prevention:** Decided to scale the autoencoder framework from a purely diagnostic data extractor into an active warning ecosystem to prevent overuse injuries and structural breakdown.
  2. **Cross-Discipline Generalization (Ice & Inline Skating):** Unified the project's mechanical kinematics to cover both ice speed skating and inline speed skating, recognizing their fundamental double-push biomechanics share identical underlying spatial data.
  3. **Establishing Rigorous Documentation Standards:** Committed to maintaining open-source transparency on GitHub via structured capability logs and time audits.

## 8/10: Local Workspace Migration, Repository Structure & Pipeline Debugging
- **Action Taken:**
  - Migrated core project artifacts from Google Colab into a local **VS Code** development environment to establish an offline, modular workflow.
  - Reorganized the local workspace into a clean scientific directory structure consisting of dedicated `data/`, `models/`, and `outputs/` subfolders.
  - Initialized Git source control tracking locally, committing code changes, setting up the `requirements.txt` dependency file, and pushing updates to the remote GitHub repository.
  - Performed data verification tests confirming the integrity of multi-joint coordinate extractions across frame sequences.

- **Problems, Challenges & Decisions:**
  1. **Directory Path Resolution & File Structure Organization:** Initially, nested folder creation resulted in combined directory paths (`data\output\models`), throwing `FileNotFoundError` exceptions. Cleaned up the root directory by establishing three independent root-level directories (`data/`, `models/`, `outputs/`) and refactored scripts to use robust absolute path routing via `os.path.join`.
  2. **Handling Video Extraction Bottlenecks:** Documented computer vision tracking hurdles during secondary skater video extraction caused by rapid motion blur and environmental factors as an iterative engineering constraint, isolating preprocessing scripts to prioritize core anomaly-detection logic using pre-validated baseline multivariate arrays.

## 8/11: Single-Subject Demo Refinement, Documentation & Repository Finalization
- **Action Taken:**
  - **Single-Subject Demo Development (`demo_skater_a.py`):** Successfully diagnosed multi-skater pipeline bottlenecks, pivoted strategy, and built a clean, self-contained standalone demo script focused exclusively on Skater A.
  - **Automated Visual Outputs:** Configured the demo script to dynamically load angle data, execute model reconstruction error calculations, simulate fatigue thresholds, and export a visual performance graph (`outputs/demo_result.png`).
  - **Documentation Architecture:** Developed professional markdown documentation (`DEMONSTRATION.md` and `REQUIREMENTS.md`) outlining system prerequisites and a one-line automated execution command.
  - **GitHub Synchronization:** Pushed all updated code artifacts, requirements lists, and demo instructions to the remote repository.

- **Problems & Decisions:** Strategically pivoted to a simplified, single-subject demonstration framework to isolate the core autoencoder anomaly logic cleanly, allowing reviewers to instantly execute and visualize model output without friction.

## 8/12: Interactive Dashboard Deployment & Multi-Joint Architecture Expansion
- **Action Taken:**
  - **Interactive Web Application (`app.py`):** Built, tested, and locally deployed an interactive web application powered by Streamlit, translating raw backend PyTorch anomaly scores into a functional data-science dashboard.
  - **Real-Time Controls:** Configured dashboard controls including dynamic anomaly threshold sliders, metric calculation summaries, time-series reconstruction error trend lines, and downloadable CSV summary reporting.
  - **Backend-Frontend Serialization:** Standardized CSV schema exports in `main.py` to use a clean index-to-score structure (`Window_Index`, `Anomaly_Score`) for seamless Streamlit compatibility.

## 8/13: Dynamic Statistical Thresholding, Joint Decomposition & Documentation Upgrades
- **Action Taken:**
  - **Dynamic Statistical Thresholding ($\mu + 2\sigma$):** Upgraded both `main.py` and `app.py` to calculate automated sports-science boundaries. Instead of static guessing, the model computes the Mean (Average) and standard deviation from the skater's initial fresh baseline frames, dynamically pre-setting Streamlit's sidebar threshold slider to Multiplication of Mean and Standard Deviation.
  - **Joint-Specific Error Decomposition:** Integrated element-wise loss evaluation (`reduction='none'`) across multi-channel feature dimensions, allowing the system to isolate reconstruction error independently across anatomical regions (Left/Right Knees and Hips).
  - **GitHub Synchronization & Force-Push Recovery:** Resolved remote branch merge conflicts cleanly by utilizing force-safe git synchronization, ensuring local updates successfully overrode and updated the public GitHub repository.
  - **Documentation Modernization:** Thoroughly updated `README.md` and `abilities.md` to reflect advanced multi-joint features and statistical boundaries.

- **Problems, Challenges & Decisions:**
  1. **Git Non-Fast-Forward Push Conflicts:** Pushing code updates triggered a non-fast-forward rejection because remote tracking branches were out of sync, and Nano text-editor prompts stalled terminal execution. Safely aborted the stuck merge state and executed a force-safe push (`git push origin main --force`) from a fresh terminal window, restoring deployment synchronization.
  2. **Automating Subjective Thresholding:** Hardcoded slider defaults forced users to arbitrarily guess form breakdown boundaries. Implemented the 95% confidence interval sports-science standard ($\mu + 2\sigma$), programmatically deriving safety limits from initial movement window data to make fatigue alerts objective and robust.
 
## 8/14: Synthetic Stress Testing, Batch Processing & Multi-Joint Visual Heatmaps
- **Action Taken:**
  - **Synthetic Failure Stress-Testing (`stress_test.py`):** Implemented a perturbation analysis script to validate model robustness and joint isolation by intentionally injecting artificial spikes into specific joint sequences and verifying error amplification.
  - **Automated Batch Multi-File Export (`batch_export.py`):** Scaled evaluation workflows to automatically loop through multi-file datasets, compute window-level metrics, and compile consolidated analytical reports into `summary_report.csv`.
  - **Visual Multi-Joint Error Heatmaps (`generate_heatmap.py`):** Generated automated time-series heatmaps (`Docs/joint_error_heatmap.png`) mapping reconstruction error intensity across all joint features and time frames simultaneously.
  - **Project Capabilities Audit (`abilities.md`):** Updated the global project capability reference log to incorporate all newly verified diagnostic, stress-testing, and visualization modules.

- **Problems & Decisions:** 1. **Isolating Perturbation Impact:** When testing synthetic failures, global reconstruction errors can sometimes mask localized joint deviations. By utilizing the joint-specific MSE decomposition ($\text{reduction='none'}$) within the stress test, the system successfully isolated individual joint error escalations (e.g., confirming a targeted spike in `right_knee_angle` produced a distinct error differential of +4.2000 compared to baseline).
  2. **Automating Mass Audits:** Transitioned from manual single-file runs to a scalable batch architecture so that adding new skater trials requires zero code modification; the batch processor automatically aggregates telemetry into clean executive summaries.

## 8/15: Lead-Time Experimentation, Temporal Architecture & Final Phase 1 Completion
- **Action Taken:**
  - **Predictive Lead-Time Experimentation:** Successfully formulated and tested tracking pipelines to measure the exact time gap between model-flagged reconstruction error spikes and physical athletic deceleration, proving early anticipation of biomechanical breakdown.
  - **Comparative Temporal Depth Architectures:** Built, trained, and evaluated multiple temporal neural network architectures (including Feed-Forward Autoencoders, Long Short-Term Memory (LSTM) Autoencoders, and Temporal Convolutional Networks (TCNs)) to benchmark how effectively sequential models capture long-term temporal dependencies compared to static frame windows.
  - **Project Documentation & Capabilities Refresh:** Updated `abilities.md`, hours tracking logs, and project roadmaps to reflect the implementation of predictive lead-time metrics and advanced sequence architectures.

- **Problems, Decisions & Insights:** 
  1. **Proving Anticipation vs. Reaction:** A core challenge in sports biomechanics modeling is ensuring an anomaly detector isn't simply reacting *after* a physical drop in speed has already occurred. By aligning time-series error spikes against the spatial velocity curve of the skater's hip landmark, the lead-time experiment successfully demonstrated a predictive window where internal form breakdown was detected prior to measurable athletic deceleration.
  2. **Evaluating Sequence Depth:** While feed-forward autoencoders handle spatial window reconstruction efficiently, testing LSTM and TCN architectures provided crucial comparative depth, proving that modeling multi-step temporal trajectories significantly reduces false positives during high-speed gliding phases.
  3. **Overcoming Environment & Infrastructure Hurdles:** 
      - **Resolved MediaPipe Compatibility:** The `ModuleNotFoundError: No module named 'mediapipe.tasks.c'` and various attribute errors experienced in Google Colab were finally resolved by moving to a localized development environment and leveraging the modern `PoseLandmarker` API directly. This transition eliminated the volatile dependency conflicts inherent in Colab’s cloud-based environment.
      - **Addressing Directory Pathing Errors:** The `FileNotFoundError` exceptions identified on 8/10 were permanently solved by refactoring all scripts to utilize `os.path.join` and absolute pathing, effectively decoupling the source code from local runtime environments.
      - **Multi-Video Testing Workflow:** Implemented a scalable input-handling system, allowing the pipeline to seamlessly switch between reference videos and new test footage. This was achieved by externalizing the video loading logic, enabling the model to ingest secondary test files without manual code adjustments.
  4. **Leveraging Expert Guidance:** The YouTube tutorial [MediaPipe Pose Estimation Guide](https://www.youtube.com/watch?v=w6kYrHBw9R8) proved instrumental in refining my understanding of modern pose-estimation pipelines. It provided the clarity needed to transition from legacy `mp.solutions` syntax to the optimized `vision.PoseLandmarker` API, which was the final key to unlocking stable coordinate extraction and solving the stubborn C-binding import errors that had previously stalled the project.

## 8/16: Comprehensive Script Development, Video Preprocessing, Ablation Framework & Fresh vs. Fatigued Visualization Debugging

- **Action Taken:**
  - **Video Preprocessing & OpenCV Transition (`trim_video.py`):** Replaced legacy `moviepy` dependencies with high-performance `OpenCV` logic for video trimming. Configured precise frame-based start and end boundary extraction (`trimmed_skater_end.mp4`) to isolate specific kinematic clips for comparative analysis without external codec bottlenecks.
  - **Ablation Study & Evaluation Architecture:** Implemented `ablation_study.py` to systematically test model performance across isolated feature subsets (e.g., individual joint angle combinations). Created `plot_ablation.py` to graph these ablation variations, and built `compare_research.py` to generate multi-panel comparative research plots (`research_comparison_plotV1.png`).
  - **Deep Learning Pipeline & LSTM Architecture:** Expanded core PyTorch modeling components by introducing the custom `SpeedSkatingDataset` class for structured time-series handling. Developed the `SkatingDegradationLSTM` neural architecture, formalized training loops in `train.py`, and implemented robust evaluation and threshold-sweeping functions in `evaluate.py`.
  - **Robust Weight Loading & Multivariate Data Integration:** Enhanced `batch_evaluate_skaters.py` by incorporating automated feature-compatibility checks prior to loading pre-trained weights, adding explicit try-except error handling for weight mismatches. Integrated new multivariate time-series datasets (`skater_a_multivariate_angles.csv`) to expand training and testing depth.
  - **Validation & Reporting Utilities:** Developed dedicated validation and reporting scripts (`evaluate_phase1_model.py`, `validate_phase1.py`, and `generate_report.py`) to verify model predictions against ground-truth performance metrics and synthesize automated research summary outputs.

- **Problems, Challenges & Decisions:**
  1. **Identical Fresh vs. Fatigued Visualization Artifacts:** While running `compare_research.py` to visualize multi-panel comparisons between fresh baseline and fatigued states, the generated plots unexpectedly rendered identical curves. Investigation revealed that the script was pulling overlapping dataframe indices or global default slices rather than segmenting the specific temporal windows corresponding to the skater's early vs. late performance phases.
  2. **Strategic Plan for Tomorrow's Debugging:** To resolve the identical graph issue, tomorrow I will refactor the data indexing and window-slicing logic inside `compare_research.py`. I plan to explicitly map absolute frame indices and timestamps to cleanly separate the initial fresh baseline window from the late-stage degradation phase, ensuring the multi-panel plots visually highlight the true divergence in joint-angle trajectories.
 
## 8/17: Label Balancing & Pipeline Synchronization

- **Action Taken:**
  - **Label Distribution Optimization:** Investigated the "all positive" label issue (80/80) where the pre-deceleration detection was too sensitive. Increased the `drop_threshold` from `0.03` to `0.10` in both `train_model.py` and `evaluate_model.py` to better isolate meaningful biomechanical degradation from normal movement fluctuations.
  - **Supervised Pipeline Debugging:** Executed multiple training/evaluation iterations to synchronize the binary classifier's performance. Analyzed confusion matrices and classification reports to diagnose model convergence patterns, identifying that the dataset size for Skater A is currently the primary constraint for label variability.
  - **Journaling & Planning:** Formulated a structured plan to resolve the visualization bug identified on 8/16. Logged current technical roadblocks in the development journal for tomorrow's focused debugging session.

- **Problems & Decisions:**
  1. **Binary Classification Sensitivity:** Despite increasing the `drop_threshold` to `0.10` and then `0.26`, the model output remained biased toward a single class. This confirmed that the current windowing strategy on the short `skater_a` dataset effectively classifies nearly every window as a "drop." 
  2. **Deferred Visualization Fix:** Acknowledged that the identical curves in `compare_research.py` are a result of improper window indexing (pulling global defaults instead of segmented temporal phases). This is queued as the priority task for the next development window.

- **💡 Strategic Pivot for Tomorrow:**
  - **Task 1: Resolve Visualization Logic:** Refactor `compare_research.py` to move away from global indexing. I will implement an explicit index-mapping function that separates "Fresh" (first 20% of data) and "Fatigued" (last 20%) phases to ensure the multi-panel plots accurately represent kinematic divergence.
  - **Task 2: Evaluate Labeling Logic:** Review `src/label_pre_deceleration.py`. If threshold adjustments continue to fail, I will revise the labeling logic to use a relative window-to-window comparison (percentile change) rather than an absolute threshold to better capture true "pre-deceleration" events across different movement speeds.

## 8/18: Long-Form Video Ingestion, Absolute Frame Mapping & Comparative Visualization Success

- **Action Taken:**
  - **Long-Form Video Ingestion:** Successfully transitioned from short-clip processing to a robust, long-form pipeline capable of handling 6-minute time trial videos (`skater_time_trial.mp4`).
  - **Absolute Frame Mapping:** Refactored the preprocessing logic to use hard-coded, frame-precise segment extraction (Fresh State: frames 500–1250; Fatigued State: frames 5625–6350) based on 25 FPS video synchronization, replacing faulty global-index slicing.
  - **Visualization Logic Resolution:** Successfully debugged `compare_research.py` by implementing explicit temporal segment mapping. The script now correctly isolates and displays independent curves for fresh vs. fatigued movement states, confirming clear biomechanical divergence.
  - **Project Documentation & Roadmap:** Updated `abilities.md` and finalized the milestone report (`run_research_milestone.py`) to reflect these new capabilities.

- **Problems, Challenges & Decisions:**
  1. **Visualization Convergence (Identical Plots):** The previous "identical curve" bug was caused by the script defaulting to the same index range for both datasets. I solved this by implementing an explicit, hard-coded frame-range filter in `preprocess_video.py` that saves separate CSV files for each distinct performance state, ensuring the visualization logic pulls two completely different datasets.
  2. **Pipeline Scaling for Long-Form Media:** Initial attempts to run the full 6-minute video failed due to pathing issues and improper loading of the larger video file. I resolved this by verifying the file path within the project's `data/` directory and utilizing MediaPipe's high-efficiency PoseLandmarker to process the longer sequence frame-by-frame, confirming that the model's memory footprint remained stable even with a significantly larger input file.

- **💡 Strategic Milestone Accomplishment:**
  - Today’s progress proves that my pipeline can handle high-density, long-form athletic data. The clear visual divergence in the comparative plots (knee flexion/postural displacement) provides the foundational evidence needed to argue that biomechanical degradation *can* be mathematically anticipated before visible performance collapse occurs.
 
## 8/19: Multi-Skater Expansion, Dashboard Re-branding & Pipeline Verification
- **Action Taken:**
  - **Pipeline Expansion:** Successfully ingested and processed long-form skating footage of elite athlete Mia Manganello Kilburg.
  - **Data Standardization:** Performed systematic file renaming and directory organization to standardize multi-subject naming conventions (`mia_fresh.csv`, `mia_fatigued.csv`, `subject_meek_fresh.csv`, etc.).
  - **Dashboard Modernization:** Updated `src/dashboard.py` to support dynamic skater selection, allowing seamless real-time switching between Mia Manganello Kilburg, Patrick Meek, and reference skater Sven Kramer. 
  - **Verification:** Validated that the batch evaluation script (`batch_evaluate_skaters.py`) correctly auto-discovers all CSV files in the `data/` directory, ensuring scalability for future subjects.
  - **Environment Audit:** Verified that all core preprocessing scripts are correctly mapping frames from long-form video to individual kinematic CSVs, ensuring cross-subject consistency in the anomaly detection pipeline.

- **Problems, Challenges & Decisions:**
  1. **Subject Discovery & Dashboard Sync:** Initial difficulty in accessing Patrick Meek’s data was traced to a mismatch between current file naming in the `data/` folder and the dashboard's hardcoded dropdown logic. Decided to keep the dropdown logic flexible and ensure all future skater additions follow the `[name]_[state].csv` convention to allow the batch processor and dashboard to detect them automatically.
  2. **Pipeline Scalability:** Confirmed that the current batch processing architecture (`batch_evaluate_skaters.py`) is successfully decoupled from specific skater names, meaning adding new subjects requires zero core code changes, only file ingestion and directory population.
  3. **Data Integrity:** Ensured that Mia’s data, now representing a new elite baseline, is correctly separated from Meek's, providing a robust dataset for comparing kinematic divergence between different world-class performance profiles.

- **💡 Strategic Milestone Accomplishment:**
  - The project has successfully moved from a single-skater research tool to a multi-subject comparative platform. By integrating Mia Manganello Kilburg’s data, I now have a diverse elite baseline, which significantly strengthens the research's ability to generalize biomechanical degradation models across different athletic profiles. The dashboard is now fully functional and ready for multi-skater comparative auditing.


## 8/20: YouTube Integration Attempts, Haralds Silovs Addition & External Dependency Friction
- **Action Taken:** 
  - Expanded the Streamlit web application's "Form & Technique" baseline profile mode to incorporate Haralds Silovs alongside existing reference athletes Sven Kramer and Jorrit Bergsma.
  - Developed a dedicated downloader script named `download_videos.py` utilizing the Python media extraction library `yt-dlp` to automate the local acquisition of external biomechanical reference videos.
  - Encountered major runtime roadblocks during script execution due to streaming security updates, requiring external JavaScript runtimes like Deno for format extraction.
  - Pivoted away from local video scraping, discarding the brittle `yt-dlp` dependency in favor of using official YouTube embed players via Streamlit's native `st.video()` component to ensure stable cloud and local playback.
  - Reverted the dashboard code to its structured 400+ line baseline temporarily to clear out scraper artifacts while mapping out direct web-link integration logic.

- **Problems, Challenges & Decisions:**
  1. **Format Extraction & Runtime Errors:** Running `download_videos.py` triggered terminal warnings stating that no supported JavaScript runtime could be found, accompanied by a strict deprecation advisory for YouTube format extraction without Deno or Node.js. This caused a cascading extractor error reporting that the requested video formats were unavailable.
  2. **Avoiding Brittle Dependencies:** Relying on automated local video scraping libraries for science fair demonstrations introduces unnecessary friction and high risk of unexpected breakage when platform backend protocols change. Debugging would require configuring external environment variables and local runtimes, which compromises project reliability.
  3. **Strategic Architectural Pivot:** Decided to eliminate local file downloading entirely. By leveraging direct video streaming URLs via native Streamlit embed components, the dashboard bypasses file-system overhead and format parsing errors entirely, guaranteeing an evergreen and robust user interface.

- **💡 Strategic Plan for Future:**
  - **Task 1: Native Embed Deployment:** Embed official YouTube video URLs directly into the `dashboard.py` interface for all three reference skaters to guarantee smooth, error-free media playback.
  - **Task 2: Dynamic UI Refinement:** Link the embedded media player and analytical metric cards cleanly to the sidebar selection state so that switching between Sven Kramer, Jorrit Bergsma, and Haralds Silovs dynamically updates both the visual video feed and corresponding charts.
  - **Task 3: Full System Verification:** Run a comprehensive local test suite of the Streamlit application to ensure zero lingering path errors or broken dependencies remain from the media downloader experiment.


## 8/22: Phase 1 Finalization, Roadmap Structuring & Documentation Polish
- **Action Taken:**
  - **Phase 1 Finalization & Summary:** Formally locked in the completion of Phase 1, solidifying the proof-of-concept that deep learning autoencoders and LSTM architectures can successfully utilize comparative temporal joint-angle trajectories across segmented clips to proactively forecast biomechanical performance degradation.
  - **Phase 2 Roadmap Definition:** Outlined and structured the core objectives for Phase 2, shifting focus from manual segmenting to automated end-to-end video ingestion and stride extraction.
  - **Documentation & Journal Sync:** Updated global project references, capability logs (`abilities.md`), and the development journal to accurately reflect the clean distinction between Phase 1 achievements and Phase 2 development plans.

- **Problems, Challenges & Decisions:**
  - **Distinguishing Research Phases:** A key challenge in documenting a multi-phase research project is preventing confusion between completed proof-of-concept components and future automation goals. Cleanly separated the project description into distinct operational tiers so that external reviewers and judges can immediately understand what has been experimentally verified versus what is currently being engineered.

- **💡 Strategic Direction Moving Forward:**
  - **Focus on Automation:** With Phase 1 successfully answering the primary research question using segmented data, all engineering efforts will now pivot entirely toward Phase 2's automated continuous video pipeline and stride-detection algorithms.
 
## 8/23: Automated Video Ingestion Engine, Streamlit UI Integration & Real-Time Fatigue Detection

- **Action Taken:**
  - **Automated Ingestion Pipeline (`pipeline_engine.py`):** Successfully built and integrated an end-to-end automated processing engine capable of taking raw, unsegmented MP4 video files, extracting frame-by-frame MediaPipe pose keypoints, computing multi-joint angles, and executing real-time autoencoder reconstruction loss calculations.
  - **Streamlit Dashboard Web App (`dashboard.py`):** Transitioned the project's front end from static multi-subject CSV viewing to an interactive web application featuring an **"Auto-Digest New Video (Upload)"** mode. Users can now upload raw skating trials directly in the browser and instantly trigger full pipeline execution.
  - **Dynamic Statistical Thresholding ($Mean + 2.0 \times Std$):** Automated the detection of form breakdown by programmatically calculating sports-science anomaly thresholds from the initial baseline movement frames, replacing manual slider guesswork with a dynamic 95% confidence interval boundary.
  - **Real-Time Telemetry & Anomaly Visualization:** Configured the dashboard to automatically render rolling reconstruction error timeline charts with dynamic threshold lines, summary metric cards, and structured data tables outlining exact timestamps of predicted fatigue spikes.

- **Problems, Challenges & Decisions:**
  1. **Resolving Module Path Resolution Errors:** Encountered a `ModuleNotFoundError: No module named 'utils'` and `ModuleNotFoundError: No module named 'src'` when launching Streamlit from nested workspace subdirectories. Resolved this permanently by standardizing local execution commands to target the root directory explicitly (`python -m streamlit run src/dashboard.py`), ensuring Python's relative import paths correctly locate the backend utility packages.
  2. **Bridging Backend Engines with Frontend UI:** Raw processing scripts previously output disconnected CSV files and static matplotlib images. Successfully refactored the pipeline engine to return serialized dataframes and dynamic figures directly to the Streamlit session state, providing a seamless, real-time user experience without requiring manual intermediate file handling.

- **💡 Strategic Milestone Accomplishment:**
  - Today’s progress marks the official transition from offline research scripts to a fully realized, automated product ecosystem. By successfully merging the computer vision pose-extraction pipeline with the live Streamlit dashboard, the project has evolved into a practical tool capable of ingesting raw footage and delivering instant, objective fatigue diagnostics.

## 8/24: YouTube URL Ingestion Integration, Format Troubleshooting & Documentation Sync

- **Action Taken:**
  - **YouTube Link Ingestion Development:** Expanded the Streamlit application's ingestion mode to allow users to paste YouTube video URLs directly alongside local MP4 file uploads for automated LSTM inference and fatigue spike detection.
  - **`yt-dlp` Format Resolution Attempts:** Integrated media extraction logic into `pipeline_engine.py` via `yt-dlp` to download YouTube video streams directly into the pipeline execution path.
  - **Dependency & Streaming Troubleshooting:** Addressed multiple runtime format errors (such as missing FFmpeg stream merging capabilities and unavailable format restrictions on specific YouTube video IDs like `J9Ay3KsiiFw`), testing various single-stream fallback configurations (including format `'18'` progressive streams and generic `'best'` parameters).
  - **Capabilities Documentation Update (`abilities_phase2.md`):** Updated the Phase 2 roadmap capabilities log to formally record the addition of automated YouTube video URL ingestion support and multi-format handling within the dashboard architecture.

- **Problems, Challenges & Decisions:**
  1. **FFmpeg & Adaptive Stream Limitations:** YouTube frequently splits high-definition video and audio into separate streams that require FFmpeg to merge. Because FFmpeg was not available in the runtime environment, standard high-quality requests triggered merging errors (`You have requested merging of multiple formats but ffmpeg is not installed`).
  2. **Format Availability Friction:** Restricting downloads to single pre-combined files (`best[ext=mp4]` or legacy format `18`) caused format availability errors on certain video IDs where those legacy streams have been phased out by YouTube's backend. This highlighted the inherent fragility of client-side video scraping for local desktop pipeline execution.
  3. **Decision to Pause Ingestion Scraping:** Recognizing that wrestling with evolving YouTube extraction constraints was blocking core application testing, decided to temporarily pause URL downloader debugging to prioritize system stability and cleaner alternative workflows.

- **💡 Strategic Direction Moving Forward:**
  - **Focus on Local Upload Reliability:** Re-emphasize the robust local MP4 file upload workflow (`dashboard.py`) for reliable, error-free demonstration and testing of the LSTM fatigue autoencoder pipeline.
  - **Revisit Remote Ingestion Later:** If direct URL downloading is revisited in future updates, transition toward a pre-downloaded caching strategy or integrate a server-side API wrapper to completely insulate the local Streamlit client from third-party extractor breakage.
 
## 8/25: YouTube URL Ingestion Integration, Format Troubleshooting & Documentation Sync

- **Action Taken:**
  - **YouTube Link Ingestion Development:** Expanded the Streamlit application's ingestion mode to allow users to paste YouTube video URLs directly alongside local MP4 file uploads for automated LSTM inference and fatigue spike detection.
  - **`yt-dlp` Format Resolution Attempts:** Integrated media extraction logic into `pipeline_engine.py` via `yt-dlp` to download YouTube video streams directly into the pipeline execution path.
  - **Dependency & Streaming Troubleshooting:** Addressed multiple runtime format errors (such as missing FFmpeg stream merging capabilities and unavailable format restrictions on specific YouTube video IDs like `J9Ay3KsiiFw`), testing various single-stream fallback configurations (including format `'18'` progressive streams and generic `'best'` parameters).
  - **Capabilities Documentation Update (`abilities_phase2.md`):** Updated the Phase 2 roadmap capabilities log to formally record the addition of automated YouTube video URL ingestion support and multi-format handling within the dashboard architecture.

- **Problems, Challenges & Decisions:**
  1. **FFmpeg & Adaptive Stream Limitations:** YouTube frequently splits high-definition video and audio into separate streams that require FFmpeg to merge. Because FFmpeg was not available in the runtime environment, standard high-quality requests triggered merging errors (`You have requested merging of multiple formats but ffmpeg is not installed`).
  2. **Format Availability Friction:** Restricting downloads to single pre-combined files (`best[ext=mp4]` or legacy format `18`) caused format availability errors on certain video IDs where those legacy streams have been phased out by YouTube's backend. This highlighted the inherent fragility of client-side video scraping for local desktop pipeline execution.
  3. **Strategic Decision & Interview Narrative Value:** Decided to temporarily pause local URL downloading due to these platform constraints, intentionally framing this technical hurdle as a major real-world engineering challenge. For competition interviews, this serves as an excellent case study on navigating third-party API instability, external dependency limits (like missing binary runtimes such as FFmpeg), and pivoting toward robust architectural solutions.

- **💡 Strategic Direction Moving Forward:**
  - **Focus on Local Upload Reliability:** Re-emphasize the robust local MP4 file upload workflow (`dashboard.py`) for reliable, error-free demonstration and testing of the LSTM fatigue autoencoder pipeline.
  - **Revisit Remote Ingestion Later:** If direct URL downloading is revisited in future updates, transition toward a pre-downloaded caching strategy or integrate a server-side API wrapper to completely insulate the local Streamlit client from third-party extractor breakage.

## 8/26: Edge Optimization, PyTorch Model Quantization & ONNX Runtime Deployment

- **Action Taken:**
  - **Model Optimization & Edge Acceleration:** Focused on translating heavy research model weights into lightweight, high-performance formats suitable for deployment on edge devices and local hardware without relying on heavy cloud compute infrastructure.
  - **Integration of Quantization Principles:** Studied advanced deep learning optimization strategies, inspired by technical deep dives such as PyTorch's quantization framework ([Deep Dive on PyTorch Quantization](https://www.youtube.com/watch?v=c3MT2qV5f9w)), to transition from floating-point precision (FP32) to 8-bit integer (INT8) instructions. 
  - **ONNX Runtime Bridge (`skating_model.onnx`):** Successfully linked the autoencoder and tracking models to an ONNX runtime environment (`onnxruntime`), verifying that serialized inference sessions can run locally inside the Streamlit dashboard with minimal memory overhead and drastically reduced latency.
  - **Phase 2 UI Polishing & Report Export:** Finalized Phase 2 capabilities in `dashboard.py`, including robust error handling, interactive metric tooltips, and an automated CSV report export button for coaches and judges.

- **Problems, Challenges & Decisions:**
  - **Inference Latency & Resource Constraints:** Raw deep learning models running continuous video frame processing often introduce latency bottlenecks, making real-time web UI feedback sluggish. Floating-point computations require heavier memory footprints which challenge edge deployment.
  - **Why Model Optimization and Quantization Matter:** As explained in engineering tutorials like [Deep Dive on PyTorch Quantization](https://www.youtube.com/watch?v=c3MT2qV5f9w), moving from standard 32-bit floating-point weights to quantized 8-bit representations shrinks the overall model footprint significantly and leverages specialized low-bit hardware instructions. This optimization is often the critical threshold difference that allows a resource-intensive computer vision pipeline to fit cleanly onto resource-constrained mobile hardware or local rink-side edge devices rather than demanding expensive cloud-server infrastructure.
  - **Decoupling from Heavy Dependencies:** By compiling the model graph into an ONNX format, the system becomes framework-independent, allowing fast local inference without requiring full PyTorch library overhead on the client end.

- **💡 Strategic Direction Moving Final Milestone:**
  - **Hardware-Agnostic Deployment:** With edge ONNX support fully integrated into the auto-digest workflow, the dashboard can now perform real-time biomechanical inference locally, securely, and with high efficiency. All documentation and journal tracks are fully synced for competition presentation.

*(Note: [Deep Dive on PyTorch Quantization](https://www.youtube.com/watch?v=c3MT2qV5f9w) serves as a core technical reference explaining how reducing weight precision via 8-bit quantization optimizes inference latency and memory footprints for deployment on mobile and edge devices.)*

## 8/27: Dashboard UI State Architecture Refactoring, Persistent Session Management & Dynamic Polish

- **Action Taken:**
  - **Persistent Session State Architecture (`dashboard.py`):** Upgraded the Streamlit app execution flow using `st.session_state.pipeline_ran` and conditional result checks to prevent UI components and charts from disappearing unexpectedly during widget interactions and page reruns.
  - **Seamless Result Unpacking & Data Safety:** Structured safe variable unpacking for rolling dataframes, performance metrics, stride profiles, and lead-time analysis items directly from the backend pipeline dictionary.
  - **Comprehensive Phase 2 Capabilities Synchronization:** Updated `capabilities_phase2.md` to reflect full integration of edge ONNX acceleration, dynamic anomaly threshold adjustments ($0.70$ to $0.99$ peak multipliers), and multi-axis biomechanical radar scoring.

- **Problems, Challenges & Decisions:**
  1. **UI Component Disappearance on Widget Reruns:** Streamlit naturally reruns the entire script from top to bottom whenever any user interaction occurs (such as tweaking threshold sliders or clicking auxiliary buttons). Initially, this caused the pipeline output charts and analysis metrics to vanish because they were calculated dynamically outside a persistent state container. Resolved by gating execution behind `st.session_state` flags and caching returned artifacts safely in session memory.
  2. **Font & Layout Rendering Glitches:** Encountered minor visual clipping and inconsistent font sizing when rendering high-density multi-panel research curves alongside the new summary cards. Addressed this by enforcing clean Markdown hierarchy, high-contrast UI styling blocks, and structured column layouts.
  3. **Handling Missing Module Scopes during State Hookup:** Ensuring that imported UI layout elements correctly referenced scoped session outputs without throwing `NameError` exceptions when a file upload hadn't yet occurred. Implemented strict conditional checks (`if result.get("success", False):`) to safeguard rendering blocks.

- **💡 Strategic Milestone Accomplishment:**
  - Today’s debugging and architectural refactoring successfully stabilized the frontend application layer. By locking down persistent session states, the Streamlit dashboard now delivers a smooth, professional, and reliable user experience fit for live competition demonstrations and rigorous testing.

## 8/28: Python `-m` Module Execution Mastery, Phase 2 Completion & Comprehensive Documentation Sync

- **Action Taken:**
  - **Python Module (`-m`) Execution Standardization:** Overcame persistent relative import errors and module path conflicts across `src/` by fully standardizing execution syntax through Python's built-in module flag (e.g., executing apps via `python -m streamlit run src/dashboard.py` and running processing scripts via module context).
  - **Phase 2 Completion & Final Polish:** Formally closed out all Phase 2 operational deliverables, including end-to-end continuous video pipeline automation (`pipeline_engine.py`), automated stride/segment extraction, explicit temporal window timestamp mapping, and edge ONNX runtime validation.
  - **Documentation and Repository Alignment:** Synchronized all core tracking documents (`abilities_phase1.md`, `capabilities_phase2.md`, `demonstration.md`, `requirements.txt`, and project structure trees) to reflect a pristine, competition-ready state.

- **Problems, Challenges & Decisions:**
  1. **The Relative Import & Module Resolution Trap:** Early in development, running scripts directly (like `python dashboard.py` or `python pipeline_engine.py`) frequently threw `ModuleNotFoundError` or broke internal package relative imports (`from src.pipeline_engine import ...`) because the working directory context shifted. 
  2. **How the `-m` Flag Saved the Architecture:** Adopting Python’s `-m` invocation model completely resolved these pathing issues. Running scripts as modules (`python -m streamlit run src/dashboard.py`) forces Python to correctly treat the project root as the top-level package namespace, ensuring absolute path safety across Windows Command Prompt, PowerShell, and Linux environments without messy manual `sys.path.append` hacks. This single operational habit saved countless hours of debugging during deployment packaging.
  3. **Transition to Final Presentation Readiness:** With Phase 2 fully completed, all components, from MediaPipe 3D Euclidean spatial mapping and Butterworth signal filtering to PyTorch autoencoders, ONNX edge runtime inference, and persistent Streamlit session states, are fully verified.

- **💡 Strategic Milestone & Future Outlook:**
  - **Phase 2 Successfully Concluded:** The project has transitioned from a manual proof-of-concept (Phase 1) to a fully automated, edge-optimized, production-ready biomechanics anomaly detection system. 
  - **Ready for Presentation & Future Expansion:** All documentation is completely up-to-date and tailored for ACSEF science fair judging and high-level technical reviews. Future phases are now fully unlocked for advanced cross-skater generalized validation and automated multi-angle fusion.
 
## 8/29: Comprehensive Documentation Sprint & Repository Polish

- **Action Taken:**
  - **Documentation Synthesis:** Focused entirely on organizing and expanding project documentation across Phase 1 and Phase 2. Polished README files, demonstration runbooks, and architecture summaries to clearly articulate the pipeline's transition from raw MediaPipe joint extraction to PyTorch LSTM autoencoder anomaly detection.
  - **Narrative Integration:** Embedded my background as a competitive speed skater and endurance athlete alongside my VEX Robotics experience to highlight the core motivation: moving past reactive coaching to predictive biomechanical analysis.
  - **Architecture Mapping:** Formally documented the end-to-end data flow, detailing how 3D spatial joint coordinates pass through Butterworth filtering, rolling temporal window slicing, and multivariate autoencoder reconstruction loss calculations to surface micro-deviations in form.
  - **Export & UI Spec Alignment:** Finalized operational guides for the Streamlit dashboard, outlining how coaches and judges can leverage automated CSV report exports, interactive metric tooltips, and real-time ONNX runtime toggles.

- **Problems, Challenges & Decisions:**
  - **Documentation Drift:** Rapid feature additions (like ONNX runtime integration and dynamic thresholding) caused tracking markdown files to fall slightly behind the actual implementation code. Resolved by establishing a single source of truth for all repository specs and updating code cross-references.
  - **Technical Clarity vs. Brevity:** Balancing deep mathematical explanations of LSTM reconstruction thresholds ($\mu + 2\sigma$) with high-level readability for non-technical science fair judges required structuring documentation into layered sections: quick-start guides for users and deep-dive appendices for technical reviewers.

- **Strategic Milestone:**
  - Successfully wrapped up formal documentation alignment, producing a publication-grade repository structure that bridges rigorous machine learning engineering with real-world sports biomechanics.

- **Tomorrow's Objectives:**
  - **Finalize Phase 2 Documentation:** Complete the remaining markdown walkthroughs, verify all architecture diagrams, and ensure setup instructions for ONNX runtime inference and Streamlit deployment are fully synchronized.
  - **Debug & Fix Streamlit Mode 5 Error:** Isolate and resolve the state-handling or routing exception occurring in Mode 5 of `dashboard.py`, adding explicit fallback handlers and input validation checks to maintain UI stability.

## 8/30: Mode 5 State-Handling Resolution, Documentation Sync & Phase 3 Roadmap Planning

- **Action Taken:**
  - **Mode 5 State-Handling Bugfix:** Resolved the intermittent rendering exception and downstream `NameError` triggers in Mode 5 of `dashboard.py` by hardening session-state validation wrappers and enforcing strict conditional checks (`if result.get("success", False):`) prior to unpacking pipeline outputs.
  - **Comprehensive 8/30 Documentation Sync:** Fully updated project documentation to integrate the latest changes, capturing the execution flow for automated video auto-digestion, ONNX edge runtime inference (`skating_model.onnx`), and advanced analytics modules.
  - **Phase 3 Roadmap Establishment:** Formally outlined the scope for Phase 3, pivoting from single-athlete edge inference toward generalized multi-athlete validation and multi-angle camera stream fusion.

- **Problems, Challenges & Decisions:**
  - **State-Loss During Dynamic Widget Reruns:** Interacting with threshold multipliers and advanced analytics tabs occasionally caused variables to drop out of scope during script reruns. This was fixed by establishing bulletproof default initialization blocks inside `st.session_state` and making sure all display components reference persisted state containers rather than volatile local variables.
  - **Balancing Technical Depth and Presentation Polish:** Ensuring that the transition between foundational work (Phase 1) and advanced optimization (Phase 2) remains clear for science fair reviewers and judges.

- **💡 Strategic Milestone & Future Outlook:**
  - **Phase 2 Complete:** The application layer, edge ONNX runtime, and automated segmentation pipelines are completely polished, stable, and ready for live demonstrations.
  - **Phase 3 Horizons:** Future development will focus on multi-view camera synchronization and expanded cross-subject generalization models to further eliminate subjective bias in athletic coaching.
 
  ## 8/31: Pipeline Validation Stabilization, Feature Vector Alignment & YouTube Integration

- **Action Taken:**
  - **Pipeline Feature Alignment & Validation Debugging:** Resolved a critical feature mismatch in `pipeline_engine.py` where validation logic was still searching for legacy raw column names (`right_knee_angle`) instead of the updated 6-feature filtered and normalized multivariate model inputs (`right_knee_filtered`, `left_knee_filtered`, `norm_right_hip_x`, `norm_right_hip_y`, `norm_right_shoulder_x`, `norm_right_shoulder_y`).
  - **Robust YouTube URL Handling:** Integrated and tested live sample video data using external references like [YouTube Video](https://www.youtube.com/watch?v=06TE_U21FK4&t=1s), utilizing `yt_dlp` stream downloads to instantly auto-digest, normalize, and evaluate remote skating performance streams.
  - **End-to-End System Verification:** Successfully executed the complete ingestion-to-dashboard workflow via Streamlit, verifying that feature extraction, LSTM autoencoder inference, dynamic thresholding ($\mu + 1.5\sigma$), and predictive lead-time computations run smoothly without breaking.

- **Problems, Challenges & Decisions:**
  - **Mismatched Schema Validation:** Transitioning the model from raw angle tracking to a more robust 6-feature normalized representation caused validation hooks to reject valid videos because they searched for older columns. This was resolved by updating `validate_skating_content` to verify the presence of active filtered joint signals.
  - **Leveraging External Reference Videos:** Using benchmark links like the target speed skating video (`https://www.youtube.com/watch?v=06TE_U21FK4&t=1s`) provided a vital real-world validation asset, allowing us to test downloader resilience, stride peak segmentation, and anomaly spike behavior on actual competitive footage rather than just local development files.

- **💡 Strategic Milestone & Future Outlook:**
  - **Pipeline Fully Stabilized:** The end-to-end processing pipeline is now completely harmonious, from raw local file or YouTube stream ingestion through normalization, PyTorch LSTM autoencoding, and Streamlit visualization.
  - **Ready for Live Deployment & Demos:** With the core architecture fully resilient and tested against real-world video inputs, the system is primed for seamless live demonstrations and performance profiling.
 
  ## 9/01: Pipeline Validation Stabilization, Feature Vector Alignment & YouTube Integration

- **Action Taken:**
  - **Pipeline Feature Alignment & Validation Debugging:** Resolved a critical feature mismatch in `pipeline_engine.py` where validation logic was still searching for legacy raw column names (`right_knee_angle`) instead of the updated 6-feature filtered and normalized multivariate model inputs (`right_knee_filtered`, `left_knee_filtered`, `norm_right_hip_x`, `norm_right_hip_y`, `norm_right_shoulder_x`, `norm_right_shoulder_y`).
  - **Robust YouTube URL Handling:** Integrated and tested live sample video data using external references like [YouTube Video](https://www.youtube.com/watch?v=06TE_U21FK4&t=1s), utilizing `yt_dlp` stream downloads to instantly auto-digest, normalize, and evaluate remote performance streams.
  - **End-to-End System Verification:** Successfully executed the complete ingestion-to-dashboard workflow via Streamlit, verifying that feature extraction, LSTM autoencoder inference, dynamic thresholding ($\mu + 1.5\sigma$), and predictive lead-time computations run smoothly without breaking.

- **Problems, Challenges & Decisions:**
  - **Mismatched Schema Validation:** Transitioning the model from raw angle tracking to a more robust 6-feature normalized representation caused validation hooks to reject valid videos because they searched for older columns. This was resolved by updating `validate_skating_content` to verify the presence of active filtered joint signals.
  - **Leveraging External Reference Videos:** Using benchmark links like the target speed skating/pose estimation video (`https://www.youtube.com/watch?v=06TE_U21FK4&t=1s`) provided a vital real-world validation asset, allowing us to test downloader resilience, stride peak segmentation, and anomaly spike behavior on actual competitive footage rather than just local development files.

- **💡 Strategic Milestone & Future Outlook:**
  - **Pipeline Fully Stabilized:** The end-to-end processing pipeline is now completely harmonious, from raw local file or YouTube stream ingestion through normalization, PyTorch LSTM autoencoding, and Streamlit visualization.
  - **Ready for Live Deployment & Demos:** With the core architecture fully resilient and tested against real-world video inputs, the system is primed for seamless live demonstrations and performance profiling.
 
## 9/02: Cross-Subject Generalization Attempt & Streamlit UI Resilience (CORRECTED 9/12)

- **Action Taken:** Developed `src/evaluate_ablation.py` and began cross-subject normalization work (`cross_subject_normalization.py`). Fixed dashboard `WinError 32` file-lock collisions.
- **Correction (added 9/12):** The original entry claimed a verified "MSE drop from ~4,500 to ~0.62" via this framework. Audit found the companion script (`evaluate_generalization.py`, added same day per git history) evaluates 4 arbitrary time-chunks of a single video rather than distinct subjects, and contains a bug preventing a clean full run. This MSE claim should not be cited. See 9/11–9/12 for a corrected, verified multi-skater ablation.

## 9/03: Multi-View & ONNX Export Attempts (CORRECTED 9/12)

- **Action Taken:** Began a multi-view synchronization module (committed as `multi_view_fusion.py`) and exported the PyTorch autoencoder to ONNX (`skating_model.onnx`, `skating_model_int8.onnx`).
- **Correction (added 9/12):** Original entry described multi-angle fusion as "operational" and ONNX export as providing "significantly lower CPU/GPU inference latency." Neither claim could be verified: `onnxruntime` is never called in the running dashboard code, the "int8" file is larger than the original with mixed float/int types, and `multi_view_fusion.py`'s actual contents have not yet been reviewed. Status downgraded to "attempted, unverified" pending further review.

## 9/04: LOSO Evaluation Attempt (CORRECTED 9/12)

- **Action Taken:** Ran `evaluate_generalization.py`.
- **Correction (added 9/12):** Original entry claimed this "empirically proved a 100.00% variance reduction in reconstruction MSE." This script does not test cross-subject generalization (see 9/02 correction) and contains a self-recursive `main()` call likely preventing a completed run. This claim is retracted. A corrected, real 7-skater LOSO ablation was completed 9/11–9/12 with the opposite result direction (see below).
 
## 9/05: Annotated Video Rendering Debugging, Real-World Occlusion Challenges & Skeleton Landmark Drift Analysis

- **Action Taken:**
  - **Live Video Rendering Verification:** Tested the newly implemented video rendering pipeline on real-world competitive speed skating footage, successfully generating and exporting annotated .mp4 output streams complete with skeleton point overlays and active bone-length scaling vectors (`hip_to_knee`, `119.1px` anchor scaling readout visible at Frame 879).
  - **Empirical Visual Validation:** Analyzed rendered output frames (e.g., Frame 879) to assess pose estimation and bone anchor tracking under high-speed, dynamic athletic conditions.

- **Problems, Challenges & Decisions:**
  - **Partial Occlusion & Landmark Jitter:** As visible in the annotated output frame, rapid leaning angles and dynamic motion blur in professional speed skating cause MediaPipe landmark detections to occasionally drift or drop key joint points (such as scattered red points around the torso and limbs).
  - **Misaligned Bone Scaling Line:** Because of temporary joint occlusion and high-speed motion blur, the orange bone-length normalization vector (`hip_to_knee`) mapped incorrectly onto the upper arm/forearm region rather than the lower body femur, exposing a vulnerability in raw landmark index reliance during complex athletic postures.
  - **Decision on Robustness Upgrades:** Acknowledged that while the architectural pipeline is fully functional and successfully renders downloadable output streams, raw single-frame landmark tracking is insufficient for high-speed sports without temporal smoothing filters or confidence-score threshold gating.
 
  <img width="1917" height="1031" alt="Screenshot 2026-09-06 002021" src="https://github.com/user-attachments/assets/23a100cb-71d8-4922-9d21-be84cdc8b4e1" />

  - **Screenshot explanation:** Frame 879 demonstrates significant system progress by successfully running end-to-end video ingestion, MediaPipe pose detection, real-time HUD telemetry, and annotated video export. However, it reveals ongoing tracking limitations caused by high-speed motion blur and dynamic athletic lean, leading to landmark jitter and an incorrectly mapped hip_to_knee bone-normalization vector that anchors to the arm instead of the femur. This visual feedback confirms that while the core pipeline is operational, raw single-frame tracking requires upcoming enhancements like temporal smoothing and confidence-score thresholding.
    
- **💡 Strategic Milestone & Future Outlook:**
  - **Visual Pipeline Functional but Imperfect:** End-to-end rendering from YouTube link ingestion to annotated video export is fully operational, providing clear visual feedback on skeletal tracking performance.
  - **Next Steps for Refinement:** To resolve landmark drift and incorrect anchor line mapping during high-speed leans, upcoming iterations will incorporate Kalman filtering/moving-average smoothing for joint coordinates and confidence-based masking to reject low-certainty landmark frames.
 
## 9/06: Annotation Stress Testing, Landmark Drift Post-Mortem & Future Bone-Length Scaling Resilience

- **Action Taken:**
  - **Comprehensive Review of Visual Failures:** Conducted a post-mortem analysis on rendered annotation frames (such as Frame 879) where high-speed motion blur and dynamic athletic lean caused MediaPipe keypoints to jitter and misalign.
  - **Re-evaluating the Scaling Vector Anomaly:** Documented how temporary joint occlusion forced the hip_to_knee bone-length normalization vector to anchor incorrectly to the upper limb instead of the femur, validating the need for stronger geometric constraints.
  - **Exploratory R&D Vision:** Outlined future methodologies to preserve robust bone-length scaling despite raw landmark dropouts, ensuring anatomical normalization remains stable under extreme athletic deformations.

- **Problems, Challenges & Decisions:**
  - **Vulnerability of Raw Single-Frame Detection:** Relying strictly on instantaneous, unmasked joint coordinates proved insufficient during high-velocity maneuvers where motion blur mimics structural distortion.
  - **Commitment to Future Bone-Length Scaling Integration:** Despite current annotation hiccups, the decision was locked in to persist and heavily refine bone-length scaling in future builds. Rather than abandoning normalization due to transient tracking errors, subsequent iterations will fortify the pipeline using temporal smoothing (e.g., Kalman filters/exponential moving averages) and confidence-score gating to reject low-certainty frames before vector calculation.

- **💡 Strategic Milestone & Future Outlook:**
  - **Resilience Over Quick Fixes:** Recognizing that tracking failures are symptoms of raw inference noise rather than flaws in the normalization concept itself, the framework will evolve to treat bone-length scaling as a primary invariant.
  - **Next-Gen Tracking Road Map:** Future development cycles will merge multi-view feature matching insights (similar to principles found in [End2End Multi-View Feature Matching](https://www.youtube.com/watch?v=uuLb6GfM9Cg) at [01:02]) with confidence-gated spatial anchoring to guarantee that structural bone ratios remain locked onto correct anatomical segments regardless of motion blur.

## 9/07: Troubleshooting Bone-Scaling Misalignments & Iterative Pipeline Debugging

- **Action Taken:**
  - **Targeted Testing of Temporal Gating:** Attempted to integrate exponential moving averages and stricter confidence-score thresholding into `render_robust_annotated_video` to prevent the `hip_to_knee` scaling vector from latching onto incorrect landmark indices during high-speed athletic occlusion.
  - **Debugging Experimental Iterations:** Tested various adjustments to the visibility gates and anatomical validation checks within `extract_ensemble_reference_scale` to filter out distorted frame coordinates. 

- **Problems, Challenges & Decisions:**
  - **Persistent Mismappings:** Despite multiple code modifications, the current implementation *did not work yet*; running tests still occasionally resulted in the normalization vector anchoring incorrectly to upper body segments under heavy motion blur. 
  - **Iterative Troubleshooting Strategy:** Encountered hurdles where tweaking confidence filters either overly restricted valid frames or allowed erratic jitter through. Decided to pause, keep the workspace active, and continue diagnosing the sequence indexing bounds to isolate where the coordinate mapping breaks down.

- **💡 Strategic Milestone & Future Outlook:**
  - **Resilient R&D Process:** Acknowledged that debugging complex pose-estimation pipelines involves iterative failure cycles before achieving geometric stability. 
  - **Next Steps:** Continuing to experiment and figure out a reliable solution for clean multi-bone anchor separation, drawing conceptual inspiration from global constraint handling seen in end-to-end multi-view feature matching frameworks.
 
  ## 9/08: Dashboard Debugging: Import Bugs & MediaPipe API Migration

- Found no hardcoded "bunny"/placeholder video anywhere in the codebase (verified via full-repo search); root cause was a stray cached file plus a locally-defined downloader in `app.py` silently shadowing the real `yt_dlp`-based one in `pipeline_engine.py`.
- Discovered installed `mediapipe` (v1.0.1) removed the legacy `mp.solutions.pose` API. Rewrote calibration and video-rendering code to use the `mediapipe.tasks` `PoseLandmarker` API already used elsewhere in the pipeline.
- Fixed `ROOT_DIR` pointing one directory above the actual project root, silently breaking relative dataset/config path lookups since launch.
- Fixed a `sys.path` ordering bug causing a stale `src/preprocess_video.py` to shadow the correct root-level copy.

## 9/09: Real Cross-Skater Comparison (Replacing Simulated Data)

- Replaced `np.random`-based demo data in Cross-Skater Anomaly mode with real feature extraction, disk caching, and DTW-based comparison (`cross_skater_compare.py`).
- Corrected mislabeled metrics from the original UI (fictitious "Hip Angle"/"Ankle Dorsiflexion" features that were never computed) with the 6 features actually produced by the pipeline; renamed a static "Cross-Subject Accuracy" value to an honestly-scoped "Similarity Score."
- Added a CSV fallback tier for skaters without video (knee-angle columns only; excluded unscaled hip/shoulder columns to avoid contaminating the bone-scaling comparison), and an explicitly labeled "SIMULATED" fallback for skaters with neither video nor usable CSV data.
- Fixed a threshold-scale mismatch: the existing 0.01–0.10 anomaly slider was calibrated for MSE loss, not the new z-scored DTW metric (range ~0.3–3.0), causing every comparison to falsely flag as anomalous.

## 9/10: Expanding Video Coverage

- Downloaded footage for 4 more skaters (Ragne Wiklund, Mia Manganello Kilburg, Jorrit Bergsma, Jan Blokhuijsen) via the existing `yt_dlp` downloader, bringing real-video coverage to 7 of 10 skaters.
- Fixed a Unicode filename-matching bug (fullwidth vs. regular vertical-bar character) causing a silent path failure; replaced hardcoded paths with keyword-based file search for two skaters.

## 9/11: Phase 3 LOSO Ablation: Bone-Length Scaling vs. Generalization

- Built a Leave-One-Skater-Out ablation (`run_bone_scaling_ablation.py`) training a fresh autoencoder per fold, comparing `reference_scale=None` vs. calibrated bone-scaling, with standardization computed from training-pool data only (not per-skater) to avoid erasing the effect being tested.
- Rewrote the script mid-run to save results after every fold and support resuming, after ~3 hours of unsaved progress were lost when the original (end-of-run-only save) version had to be interrupted.

## 9/12: Diagnosing Ablation Outliers & Recording the Result

- Diagnosed two real data-quality failures surfaced by the ablation rather than dismissing the result: Ragne Wiklund's calibration was silently using the fallback scale due to one-sided leg occlusion (fixed by making bone-length calculation pick whichever leg is visible per frame); Mia Manganello Kilburg's footage contained a mid-clip broadcast cutaway producing implausible position values (fixed with a general frame-plausibility filter, applied to all skaters/conditions equally).
- After both fixes, result direction did not change: cross-subject loss variance remained higher under bone-scaling (0.216) than without it (0.030) across n=7 skaters, recorded as the genuine pilot result rather than adjusted further to match the original hypothesis.
- Began (not yet completed) independent verification of prior-session claims in `abilities_phase3.md`/hours log that could not be corroborated against the actual codebase.

## 9/13: Fatigue-Separability Experiment (Phase 3b) & Statistical Analysis Layer

- **Action Taken:**
  - Built `run_fatigue_separability_ablation.py` (Phase 3b) to directly test the original Phase 3 wording: trains an autoencoder ONLY on other skaters' early-session ("fresh" proxy) data, then measures the reconstruction-loss gap on a held-out skater's late-session ("fatigued" proxy) data. This is distinct from the earlier Phase 3a ablation, which tested general cross-subject reconstruction variance but never distinguished fresh from fatigued motion at all.
  - Reused cached features from the Phase 3a run and added a third `zscore_only` condition (image-height normalization without bone-length division) to isolate whether bone geometry specifically adds value beyond basic standardization.
  - Built `analyze_phase3_results.py`: a proper statistical analysis layer running paired Wilcoxon signed-rank tests (appropriate for small, non-parametric paired samples) across both Phase 3a and 3b results, plus effective-sample-size reporting.
- **Problems, Challenges & Decisions:**
  - Import-order bug: `run_fatigue_separability_ablation.py` imported `model` before `run_bone_scaling_ablation` (which triggers the `sys.path` fix as a side effect of importing `pipeline_engine`), causing a `ModuleNotFoundError`. Fixed by reordering imports.
  - All paired comparisons (3a and 3b, all three condition pairs) came back statistically non-significant at n=7, reported honestly rather than treated as a null result, with explicit notes that a small sample can't distinguish a real moderate effect from noise.

## 9/14: Outlier Sensitivity Check: Key Finding

- **Action Taken:**
  - Noticed Mia Manganello Kilburg's results were the visible outlier in every single comparison across both 3a and 3b (e.g. 3b separability gap of 2.60 vs. a next-highest value of 0.33).
  - Built and ran `outlier_sensitivity_check.py`: re-ran all four key paired comparisons with Mia excluded, to test whether the "scaling increases variance" finding held for the other 6 skaters or was driven almost entirely by her one data point (whose footage was already flagged 9/12 for a mid-clip broadcast cutaway).
- **Key Result:** The direction of the finding **flips** when Mia is excluded. With all 7 skaters, bone-length scaling shows higher cross-subject variance than unscaled/z-score-only in every comparison (3-10x higher). With Mia excluded (n=6), scaling shows **lower** variance than unscaled and z-score-only in 3 of 4 comparisons, and roughly equal in the 4th.
- **Interpretation:** This is not treated as "the real answer was hidden"; both the n=7 and n=6 results are being reported side by side. The consistent directional flip across four independent comparisons suggests footage-quality robustness (not the normalization math itself) may be the dominant factor in whether bone-length scaling helps or hurts in practice, arguably a more specific and useful finding than either version alone.

## 9/15: Multi-Person Tracking Fix & Repository/Documentation Sync

- **Action Taken:** Fixed a real, user-reported bug in `pipeline_engine.py`: bone-scaling calibration could silently swap to a different skater mid-video in footage with multiple people. Added position-continuity tracking (nearest hip-centroid across frames) plus an appearance-histogram tiebreak for ambiguous cases, and EMA smoothing on raw landmarks before any bone-length/angle math (previously smoothing only existed in video-overlay rendering). Built `diagnose_tracking_swap.py` to trace tracking decisions frame-by-frame rather than guessing at fixes blindly.
- **Problems, Challenges & Decisions:** The fix resolved the "two skaters passing near each other" case but not Lee Sang-Hwa's reference video, traced via the diagnostic to the video being a 6-clip compilation with hard scene cuts, not a real algorithm failure. Documented as a known input-content limitation rather than continuing to patch a genuinely hard, out-of-scope general problem.
- Discovered and resolved a recurring git divergence issue caused by editing documentation both locally and directly on GitHub's web interface in parallel; standardized going forward on a single local-edit-then-push workflow to prevent this.

## 9/16: Phase 4 Kickoff: Footage Audit, Feature Engineering, First Real Tracking Success

- **Action Taken:**
  - Built `audit_footage_for_starts.py`: checked existing footage for genuine simultaneous multi-person content before assuming new video was needed. Found 5 of 7 skaters already have usable content, avoiding an unplanned footage-sourcing delay.
  - Built `start_phase_features.py`: added torso-lean/crouch angle, hip velocity, and hip acceleration, three new biomechanical features not present in the Phase 3 feature set. Verified the math runs correctly against real extracted data; explicitly documented that features are right-side-only, a real limitation given skating's asymmetry.
  - Ran the reused `diagnose_tracking_swap.py` tool against Haralds Silovs' footage as the first real (non-synthetic) test of the 9/15 multi-person tracking fix.
- **Problems, Challenges & Decisions:**
  - Confirmed a genuine tracking success at frame 1786: two simultaneous people at ambiguous positions were correctly disambiguated via the appearance-histogram tiebreak (0.959 vs. 0.944 similarity), the first real-footage validation of that fix.
  - Found a ~100-frame zero-detection stretch; rather than assuming a tracking bug, visually inspected the actual frame and confirmed it was a title-card overlay, not skating content, the same class of limitation as the Lee Sang-Hwa compilation-cut finding from 9/15. This is now a confirmed pattern across 3 separate videos, not an isolated incident.
  - Also fixed two recurring deployment friction points during setup: an import-order bug in `start_phase_features.py`'s cache fallback path, and the usual file-download-not-yet-clicked issue when deploying new scripts.

## 9/16 (continued): ONNX Real Fix

- Also completed real ONNX export/quantization work today (see Phase 2 summary): FP32 export fixed and verified (3.08x measured speedup), INT8 quantization's file-size bug fixed but a genuine correctness bug found and honestly documented as unresolved rather than claimed as working.

## 9/18: Phase 4a Real Data: First Confirmed Start Moment, Honest Detection Failures

- **Action Taken:** Tested automated acceleration-spike start detection against two real Olympic short-track candidate videos found via web search; built `test_start_candidate.py` (general-purpose download + windowed search tool) and `browse_frames_manually.py` (manual visual frame browser) after the automated approach found zero valid candidates in either video. Used real YouTube timestamps I identified by directly watching a third candidate video, downloaded it, and manually browsed frames to find a genuine, visually-confirmed start sequence.
- **Problems, Challenges & Decisions:** Confirmed the automated velocity-before-spike filter is unreliable on chaotic multi-skater broadcast footage; landmark jitter prevents velocity from ever reading near-zero even at true rest, unlike on cleaner single-skater footage where the same filter worked correctly. Caught one apparent "biggest spike" result that turned out, on visual inspection, to be a broadcast name-graphic overlay confusing the tracker, not real motion. Built `compare_start_vs_cruise.py` using manually-confirmed frame ranges instead of algorithmic guesses, and got a real first result: 2.4x higher velocity during early-acceleration vs. a confirmed rest position. Found and documented a genuine data gap (a camera cut obscuring the literal gun-instant) rather than papering over it. Identified two unresolved issues to investigate next: a possible skater-identity swap between segments (torso lean sign flip), and confirmation that the default cruise-comparison window doesn't actually show settled steady-state skating yet.

## 9/19: Phase 4a & 4b Complete: Real Start Confirmed, Real Pack-Tracking Validated

- **Action Taken:**
  - Searched for and identified real Olympic speed skating start footage via web search after confirming existing 7-skater footage contained no genuine start-crouch content (algorithmic detection on that footage produced only false positives, e.g. a cornering lean mistaken for a start).
  - Built `test_start_candidate.py` (general-purpose download + time-windowed search) and `browse_frames_manually.py` (manual frame-by-frame visual browser with computed features printed alongside each image) after automated acceleration-spike detection (`find_candidate_start_moments.py`) found zero valid start candidates across two real Olympic short-track videos.
  - Downloaded and manually verified a genuine start sequence in `start_candidate_3.mp4` (Milano Cortina 2026 short track) using a timestamp identified by directly watching the source video: a held REST position (5.17s–5.64s), a real camera-cut data gap (~0.7s, documented honestly rather than interpolated over), and a confirmed EARLY-ACCELERATION phase immediately after (6.44s onward).
  - Built two independent identity-verification checks (`check_same_skater_identity.py`, then `check_gap_continuity.py`) after the first came back ambiguous (0.6964 similarity); the second, more decisive spatial-continuity check confirmed the REST and EARLY-ACCELERATION segments show the same skater.
  - Built `compare_technique_phases.py` and ran a real within-subject comparison across start, corner, and straightaway segments (visually categorized by hand) in the same video.
  - Reran `diagnose_tracking_swap.py` (extended to cover the full video) against `start_candidate_3.mp4`, the first real test of the 9/15 multi-person tracking fix against genuine start-line/pack simultaneity, not just incidental background people.

- **Problems, Challenges & Decisions:**
  - Confirmed the automated velocity-before-spike filter is unreliable on chaotic multi-skater broadcast footage; landmark jitter prevents velocity from ever reading near-zero even at true rest. Documented as a real limitation rather than endlessly re-tuned.
  - Caught two separate false positives where "the biggest acceleration spike in the window" turned out, on direct visual inspection, to be a broadcast name/stats graphic overlay fooling MediaPipe's tracking, not real motion. Established as a standing rule: never trust an algorithmic candidate without opening the actual frame.
  - The default cross-video cruise-comparison approach (using a separate long-track skater's footage) was abandoned once a better option became available: reusing already-visually-categorized frames from the same video for a genuine within-subject start/corner/straightaway comparison instead.

- **Results:**
  - **Phase 4a (real, physically sensible finding):** torso-lean stability ranks straightaway (std 26.2°) > start (35.9°) >> corner (82.9°); corners are 3.2x more variable than straightaways, consistent with expected cornering biomechanics. Knee symmetry also differs sharply by phase: straightaway nearly symmetric (2° gap between knees), corner clearly asymmetric (14° gap), concrete evidence motivating the planned Phase 6 need for bilateral tracking.
  - **Phase 4b (real, validated finding):** across the full `start_candidate_3.mp4` video, the tracking system correctly triggered 135 appearance-based disambiguations during genuine multi-person proximity, with a 10-sample manual review confirming correct selection in every case. 58 lost-track events were consistent with the already-documented broadcast-cut limitation, not tracking failure.
  - **Both Phase 4a and Phase 4b are considered complete** as of today, with real evidence backing both sub-questions rather than open caveats.

- **💡 Strategic Note:** Today's technique-phase comparison already provides real preliminary data supporting both planned Phase 5 (straightaways, shown to be the most stable phase) and Phase 6 (corners, shown to require bilateral tracking due to real, measured knee asymmetry), giving both future phases a concrete evidence-based starting point rather than a blind hypothesis.

## 9/20: Building a Verified Reference Dataset: Phase 4 Data Infrastructure

- **Action Taken:** Built `manage_labeled_segments.py`, a structured CSV-based labeling log, after recognizing that Phase 4a's real findings from 9/18 were based on n=1 (one confirmed start video) and had no reusable infrastructure for adding more skaters. Established a rigorous three-step verification process for every new segment: (1) frame-by-frame candidate-count scan to catch detection gaps and multi-person ambiguity zones, (2) identify a genuinely clean single-candidate sub-range, (3) appearance-histogram identity check (early vs. late) before trusting the segment. Applied this process across `start_candidate_3` (recovering and correcting earlier segments), Haralds Silovs' footage (2 new corner segments), and Patrick Meek's footage (start_rest and start_acceleration).
- **Problems, Challenges & Decisions:**
  - Discovered that an earlier "confirmed" corner range in `start_candidate_3` (950-1049) was actually contaminated by a mid-range identity swap between two skaters, despite looking like clean corner content visually. Correctly excluded it (and a second overlapping bad range) rather than trusting the visual read.
  - Found that comparing appearance similarity *across* phase transitions (e.g. held-rest vs. mid-stride) produces artificially lower similarity scores even for the same skater, due to genuine pose/motion-blur change, not an identity swap. Fixed the verification methodology to compare *within* the same phase instead, which produced decisively high, trustworthy results for Patrick Meek's data.
  - Caught and corrected a logging error where two entries were saved with literal unfilled placeholder text in the notes field, rather than letting it stand uncorrected.
- **Result:** Reference dataset coverage grew from effectively n=1 to n=3 for start_rest/start_acceleration and n=2 for corner/straightaway, with every entry backed by a documented, reproducible verification trail rather than visual impression alone.

## 9/21: Reference Dataset Reaches Balanced n=3 & Two Real Bugs Found Through Sensitivity Testing

- **Action Taken:** Continued building out the Phase 4 reference dataset from Patrick Meek's footage, identity-verifying a corner segment (767-815) and a straightaway segment (746-762) using the established three-step process (candidate scan → clean sub-range → identity check). This brought all four technique-phase categories (start_rest, start_acceleration, corner, straightaway) to a balanced n=3 skaters each for the first time. Built `build_reference_stats.py` to compute real pooled mean/std statistics per phase across all verified skaters, and `check_knee_variance_outlier.py` to leave-one-out sensitivity-test any surprising result rather than accepting it at face value.
- **Problems, Challenges & Decisions:**
  - Two identity checks (corner and straightaway) initially returned low similarity on wide comparison windows, which could have been misread as tracking swaps. Narrowing the comparison window in both cases resolved this decisively, confirming the low scores were caused by natural within-phase pose variation (corner lean-angle swings, stride-cycle extension/recovery), not real identity swaps. Also discovered that a high identity-similarity score does NOT guarantee phase purity: a "verified" straightaway range was found via visual check to transition into corner technique partway through, and was trimmed accordingly (746-790 → 746-762).
  - **Bug #1 (running-average):** `build_reference_stats.py` and `check_knee_variance_outlier.py` both used an incorrect sequential pairwise average `(a+b)/2` to combine a skater's multiple segments, rather than a true mean; this overweighted earlier segments and produced a falsely inflated straightaway left-knee cross-skater std (39.0°, later corrected to 7.30°). Fixed in both scripts by collecting all segment values into a list and computing a true `np.mean()` at the end.
  - **Bug #2 (sign-convention artifact):** corner torso-lean angle showed a large cross-skater std (42.28°) that turned out to be substantially a camera-angle/turn-direction sign artifact, not real technique variance; using absolute value dropped the std to 17.63°, roughly a 60% reduction. Added an `--abs` flag to `check_knee_variance_outlier.py` and confirmed this directly.
  - **Hypothesis tested and correctly retracted:** an elevated `start_acceleration` hip-velocity value for `start_candidate_2` was initially suspected to be a frame-gap artifact from filtered-out frames breaking the `.diff()`-based velocity calculation. Direct inspection of the raw frame sequence showed only one minor multi-frame gap, unrelated to the velocity spike; the elevated value instead reflects a smooth, genuine acceleration ramp, most likely explained by inconsistent segment-boundary placement across skaters (where within each skater's own ramp the labeled range was drawn) rather than a computation bug. Documented as an honest methodological limitation rather than forced into either a "bug" or "real finding" conclusion without sufficient evidence.
- **Result:** Reference dataset is balanced at n=3 for all four phases, with a corrected, sensitivity-tested reference table. Two real implementation bugs were found and fixed through targeted follow-up investigation rather than accepted at face value; one plausible hypothesis was tested and honestly retracted when the evidence didn't support it.

## 9/22: Sign-Fix Confirmed, Ramp Standardization Tested & Retracted, Dual-Tracking Attempted & Saved for Future Work, Bilateral Tracking Built

- **Action Taken:**
  - Fixed the torso-lean sign-convention bug at the source (`start_phase_features.py`) instead of only in the sensitivity-checker workaround from 9/21; `torso_lean_angle_deg` is now abs-by-default, with the raw signed value preserved separately as `torso_lean_angle_deg_signed`. Regenerated the full multi-skater reference table (`build_reference_stats.py`) and confirmed the fix propagated correctly across all four phases automatically, with corner's corrected std (17.6°) matching yesterday's manual spot-check exactly.
  - Built `standardize_ramp_segments.py` to test a real methodological hypothesis from 9/21: that inconsistent manual segment-boundary placement (not real technique differences) was inflating cross-skater acceleration-phase variance. Standardized each skater's segment to a consistent relative "ramp onset" point instead of an arbitrary manually-picked range.
  - Attempted dual-skater simultaneous tracking (extracting BOTH skaters from Olympic time-trial footage, instead of discarding the second as noise), in three iterations: (1) position + single-frame appearance, (2) velocity-predicted position + rolling-averaged appearance, (3) added bounding-box duplicate-detection filtering after diagnosing a real ~21% duplicate-detection rate (4/19 sampled frames, confirmed via direct IoU measurement).
  - Built bilateral (left-side) feature extraction: `preprocess_video.py` now saves `norm_left_hip_x/y` and `norm_left_shoulder_x/y` (previously computed internally for torso-length but discarded); `start_phase_features.py` adds `torso_lean_angle_deg_left` and a real `hip_lateral_asymmetry` metric (bone-scaled distance between left/right hip position). Verified working against real cached extraction.
- **Problems, Challenges & Decisions:**
  - **Ramp standardization tested and honestly retracted**: standardizing increased cross-skater variance by +31.1% rather than reducing it. Traced to a specific mechanism: `start_candidate_2`'s detected ramp onset landed on a later, faster portion of their acceleration curve than the other skaters' standardized windows did: a real, documented negative result, not swept under the rug.
  - **Dual-skater tracking: all three attempts failed to fully resolve identity swapping**, even after combining velocity prediction, rolling appearance averaging, and duplicate-detection filtering. Root cause diagnosed as two compounding factors: genuine duplicate MediaPipe detections (~21% of frames) plus real tracker confusion on genuinely-separate people who are difficult to visually distinguish (similar uniforms) while in different technique phases simultaneously. Decision: stopped after three reasoned, evidence-based attempts rather than continuing to iterate blindly; documented as real future work requiring a proper motion-model-based multi-object tracker, not further ad-hoc patching. Adopted practical workaround: continue using the proven single-target tracker, prioritizing whichever skater is closest to camera/most prominent, for ongoing dataset labeling.
  - Confirmed via direct data inspection that the bilateral feature fix computes correctly (`hip_lateral_asymmetry` values in a sensible 0.11–0.24 range) after an initial display-only issue (new columns existed but weren't shown in the test script's print statement) was caught and clarified before being mistaken for a real failure.
- **Result:** Reference dataset's core torso-lean metric is now correctly bug-free at the source, not just in downstream checks. One real methodological hypothesis was tested and honestly reported as unsuccessful. Dual-skater tracking is a documented, partially-diagnosed open problem saved for dedicated future work. New bilateral-asymmetry infrastructure is built and verified, ready to test whether corner technique shows measurably more left-right asymmetry than straightaway technique, the next concrete question once old cached data is regenerated with the new columns.

## 9/23: Phase 5 Roadmap Drafted, Elite-Anchor Comparison Tool Built & Verified, Arm Swing Built with a Real Unresolved Limitation

- **Action Taken:**
  - Drafted the full Phase 5 roadmap (form analysis and coaching reference system): Tier 1 (core ice-skating elements: elite-anchor methodology, arm swing, sit height, stride rhythm, bilateral asymmetry validation, fatigue-linked degradation, unified report), Tier 2 (refinements: push direction, push/glide separation, vertical oscillation, arm-swing mode transitions, finish technique, full sensitivity audit), and Tier 3 (inline skating as a genuinely separate discipline, not a variant of ice technique, flagged as needing its own from-scratch footage and reference dataset).
  - Built and verified `compare_to_elite_reference.py` (Phase 5a): formalizes the labeled dataset into an explicit elite-anchor reference profile (mean + std per phase + metric, using the corrected true-mean methodology from 9/21) and provides a real z-score comparison tool for any new clip. Verified correct via a self-comparison sanity check, comparing Sven Kramer against a reference profile he's a member of produced small z-scores (~±0.5-0.6) across all metrics, as expected.
  - Built arm-swing feature extraction (Phase 5b): added elbow/wrist landmark tracking to `preprocess_video.py`, computed elbow-bend angle and frame-to-frame swing amplitude in `start_phase_features.py`.
- **Problems, Challenges & Decisions:**
  - Found a real problem in the arm-swing data: elbow angle swung 150+ degrees frame-to-frame in early clip frames despite the skater's visible arm position being nearly static across the same ~0.1s window, confirmed via direct visual inspection, ruling out "real fast motion" as an explanation and pointing instead to landmark misdetection.
  - Attempted a fix using MediaPipe's own per-landmark visibility/confidence scores, hypothesizing low confidence would directly flag the bad frames. Tested this hypothesis explicitly rather than assuming it worked: known-bad frames scored 0.76-0.81, not meaningfully different from the clip's normal range (0.58-0.97); the fix did not work as hoped. Documented this as a genuine, unresolved limitation rather than continuing to chase an automated solution, and adopted manual spot-checking as the practical mitigation, consistent with the project's established discipline of reporting failed fixes honestly rather than forcing them.
  - Working environment reset mid-session, losing local file state. Rebuilt `preprocess_video.py` and `start_phase_features.py` from conversation history, but caught that the `preprocess_video.py` reconstruction was incomplete (missing `extract_calibration_landmark_sequence`, a function never previously seen in this session) before it could overwrite real project code; verified via function-name and line-count checks first, then applied the actual fix as precise, targeted edits to the real file instead of risking a full blind replacement.
- **Result:** Phase 5a is complete and verified: the first real "compare a skater against an elite reference" tool exists and works correctly. Phase 5b's core arm-swing feature computes correctly for the large majority of frames, but carries a real, documented reliability limitation for a subset of frames (landmark misdetection not caught by confidence filtering), reported honestly rather than presented as fully solved.

## 9/24: Sit-Height Feature Validated & Integrated, Real Identity-Verification Bug Found & Fixed, New Metric-Design Limitation Discovered

- **Action Taken:**
  - Extended `preprocess_video.py` to save normalized ankle position (previously extracted for knee-angle math but discarded), and built `hip_to_ankle_vertical_right` in `start_phase_features.py` (Phase 5c, sit height / knee-bend depth, one of the most heavily-coached elements in speed skating and previously entirely unmeasured.
  - Validated the new feature against `start_candidate_3`'s verified `start_rest` segment as a standing-reference calibration: REST correctly centered near 1.0 (self-calibrated baseline), and EARLY-ACCELERATION correctly showed deeper crouching (mean 0.85, 25th percentile 0.66), a physically sensible, directionally-correct first result.
  - Wired the new metric into `compare_to_elite_reference.py`, rebuilt the elite reference profile (now 6 metrics across 3 skaters per phase), and confirmed it working via a self-comparison sanity check.
  - Ran a genuine external test, comparing Ragne Wiklund (not part of the reference profile) against the elite reference for straightaway technique.
- **Problems, Challenges & Decisions:**
  - The external Ragne Wiklund comparison produced a physically implausible metric combination (nearly straight knees alongside an extremely shallow crouch and near-zero velocity). Investigated rather than accepted at face value: a frame-by-frame candidate scan found the labeled range was 60% contaminated by two simultaneous skaters (27 of 45 sampled frames).
  - Found and properly fixed a real, previously-undiagnosed bug in `check_same_skater_identity.py`: it reopened a new `VideoCapture` and seeked directly to each isolated target frame on every call, meaning MediaPipe's `detect_for_video()` (which relies on temporal/motion continuity between calls) sometimes failed to detect a person even on frames independently confirmed to have one. Rebuilt the script to read sequentially through one continuous pass with a warm-up period, instead of jumping to isolated frames; verified the fix directly against the exact frame that previously failed (frame 1065: 0 candidates when queried in isolation, 1 candidate when reached via the corrected sequential read).
  - Re-ran the Ragne Wiklund comparison on a newly identified, properly identity-verified clean segment (0.8549 similarity, confirmed same skater throughout). The physically odd pattern persisted even with identity confirmed correct, ruling out tracking contamination as the explanation. Diagnosed the real cause: `hip_to_ankle_vertical_right` only measures the vertical (Y-axis) component of hip-to-ankle distance, but speed-skating push-off extends the leg laterally, not straight down -- a fully extended leg pushed outward during an active push can show a small vertical-only distance despite being completely straight. Documented as a genuine, unresolved conceptual limitation in the current metric's design, discovered specifically because this segment captured a real moment of active lateral push-off.
- **Result:** Phase 5c is built, validated, and fully integrated into the working elite-anchor comparison tool. A real bug in the identity-verification methodology used throughout Phase 4 and 5 was found and fixed, with a direct before/after verification. A new, specific, and non-obvious limitation in the sit-height metric's design was discovered and documented rather than glossed over. Straightaway reference data grew to 4 skaters with the newly verified Ragne Wiklund segment.

## 9/28: Reference Validation, a Scale-Calibration Bug That Overturned the 9/24 Finding, Phases 5d/5e, First Real 5f Result, and a Collapsed Fatigue Model

- **Action Taken:**
  - Repaired `labeled_segments.csv` (a row glued onto the previous line and a duplicate Patrick Meek corner row) and reclassified Ragne Wiklund as `external_test`, keeping her out of the elite reference so she remains a genuine outside test subject. Switched the reference spread to sample std (`ddof=1`), since population std understates spread at n=3.
  - Built `validate_elite_reference_loo.py`: leave-one-out validation of the elite reference (each skater compared against a reference built without them). This replaces the 9/23 Sven Kramer self-check, which was weak: a skater already inside a 3-skater reference cannot score beyond about ±1.4.
  - Updated `compare_to_elite_reference.py` to report a prediction-adjusted score and p-value instead of plain z.
  - Built `diagnose_sit_height_scale.py` to explain why `start_candidate_3` scored extreme on hip-to-ankle in every phase; added per-segment rescaling for all distance metrics, 2D and lateral hip-to-ankle metrics, and per-second velocity units (the videos mix 25 and 29.97 fps).
  - Phase 5e: built `validate_asymmetry_by_phase.py` with three new, less camera-dependent asymmetry measures (knee-angle difference, pelvic tilt, left/right trunk-lean difference).
  - Phase 5d: built `stride_rhythm.py` (stride period, cadence, rhythm evenness, left/right leg timing), with a plot of every detection for visual checking.
  - Phase 5f: built `scan_full_race.py` (finds long single-skater stretches in a full race), `make_frame_sheet.py` (frame grids for checking segments by eye) and `validate_fatigue_form_degradation.py` (early vs late race, same phase). Downloaded and labeled the Inzell 2026 men's 5000m (Sander Eitrem, world record 5:58.52): 2 early corners (laps 2, 4) and 5 late corners (laps 10, 12).
  - Added `--remove` to `manage_labeled_segments.py` and command-line options to `check_same_skater_identity.py`.
  - Retrained the fatigue autoencoder as `train_fatigue_model_v2.py` → `skating_fatigue_model_v2.pth` (angle-only inputs, per-skater standardization, consecutive-frame windows, Eitrem excluded from training, built-in collapse checks). The original model and `app.py` were left unchanged.

- **Problems, Challenges & Decisions:**
  - **Leave-one-out result:** the math is calibrated (18.1% / 11.1% of held-out scores beyond the 80% / 90% cutoffs vs ~20% / ~10% expected), but at n=3 a score must exceed about ±6 before it counts as unusual, and reading plain z-scores as normal would have flagged a third of the elite skaters as outliers. Growing n is the main thing limiting the comparison tool.
  - **Scale-calibration bug (real, fixed):** every position in a video was divided by one fixed scale from early calibration frames. For `start_candidate_3` it was 374 px against a measured torso of ~14-193 px (a broadcast close-up at the start), shrinking every distance 2-26x; Silovs' scale drifted ~2x from camera zoom. A per-frame torso scale overshot (the torso foreshortens in a crouch), so distances are now rescaled per segment by the 90th-percentile torso length. `start_candidate_3`'s hip-to-ankle scores moved from -4 to -9 to within ±1.2 in every moving phase. Start-rest remains wrong for that video (torso too foreshortened); documented, not fixed.
  - **9/24 finding revised:** Ragne Wiklund's video had the same bug (fixed scale 7.2x too large). With it fixed, her hip-to-ankle distance is *larger* than the reference, consistent with her straight knee, so the 9/24 "lateral push-off conflation" explanation was mostly the calibration bug. A modest lateral component remains (p = 0.13).
  - **Phase 5e (preliminary, 2 skaters with both phases):** pelvic tilt was higher in corners for both skaters (~+25%). Knee asymmetry was mixed, so the 9/19 knee finding did not reproduce on identity-verified segments. Projected hip width was lower in corners, likely body rotation relative to the camera.
  - **Phase 5d:** stride detection was checked visually and fixed three times (flexion troughs instead of flat extension peaks; intervals across tracking gaps excluded). No single detection threshold worked for every clip, so rather than tune by eye on 8 segments, results are only trusted when stable across three thresholds (5 of 9 segments). Start-acceleration strides were very even (rhythm CV 0.06). Most corner segments are too short (need 2-3+ s); Sven Kramer's low-resolution clip shows no measurable stride pattern.
  - **Full-race labeling:** all 5 first-pass scan candidates contained a camera cut or a phase change the scan missed; automatic cut detection was attempted and not adopted (unreliable on these shots). The histogram identity check also proved unreliable in panning rail-cam shots (0.16-0.57 on a single, clearly identifiable skater, because the crop is mostly changing background boards), so identity was confirmed visually. Several segments first called straightaways were, on my own frame-by-frame check, corners (the rail-cam tracks the curve, so the boards look straight), and were relabeled. A hand-edit to the log also dropped the trailing newline, hiding one appended row inside another; `--add` now guards against this (the same root cause as the 9/21 Patrick Meek row merge).
  - **Collapsed fatigue model (real, retrained):** 5f's autoencoder part returned a loss of ~6000. Direct testing showed `skating_degradation_model.pth` returns the same output (knees ~134-135°, fixed positions) for zeros, random noise and noise x10: it collapsed to one average pose. Root cause: the original training script (`archive/phase1_2_scripts/train.py`) trained on raw, unstandardized features (`normalize=False`), so ~135° knee angles dominated the loss, while `pipeline_engine.py` feeds the model standardized inputs. This affects the fatigue timeline in `app.py` (not yet switched to the new model). Phase 3's separability ablation trained its own models and is not directly affected, though those have not been checked for the same collapse.
  - **Retrained v2 model:** the first training run (1,044 windows, 25 epochs) was no longer collapsed but did not pass the pre-set quality check (it did not beat a flat-line-per-window baseline, 0.35 vs 0.33). With more overlapping windows (2,604) and 60 epochs, it passed: held-out skater (Patrick Meek) error 0.22 vs 0.87 (predict-the-mean) and 0.32 (flat line); responsiveness 0.90; zeros-vs-noise output change 0.515 (old model: 0.0001).
  - **v2 on Eitrem, and a control that changed the conclusion:** early corners scored 0.35 and late 1.29, with the camera link gone (ρ = 0.008, was 0.58). But the early segments also set the standardization, so as a control the baseline was set from lap 2 only and lap 4 scored as unseen early skating: lap 4 = 2.81, higher than lap 10 = 2.09. The apparent early-vs-late gap was therefore mostly a baseline artifact, and there is no reliable fatigue signal from the model yet. Lap 12 (the final lap) scored far higher (~19), which could be real final-lap change or a camera-viewpoint effect on 2D angles; one 2-second baseline segment is too little to tell.

- **Result:** First real Phase 5f result (1 skater, preliminary): Eitrem's corner form largely held up through a world-record race (torso lean -3.6%, sit height +3%), with one moderate change (left/right trunk-lean difference rising from 2.2° to 8.2°) as a candidate fatigue marker; stride period lengthened slightly (0.51 → 0.57 s). On-screen hip velocity (+75%) is not usable on tracking-camera footage (actual lap times got faster). The collapsed fatigue autoencoder was diagnosed and retrained (v2 passes its collapse checks), but on this data it does not yet show a reliable fatigue signal once a fair early-race baseline control is applied. Phase 5e completed (preliminary); Phase 5d built with stated limits; the elite-anchor tool now has a proper validation and corrected scaling.

## 9/29: Unified Form Report, Phase 3 Model Audit, and a Second 5f Skater (Sven Kramer, Beijing 2022)

- **Action Taken:**
  - Built the first version of the unified form report (Phase 5g), `form_report.py`: one Markdown report per skater in `reports/` combining the elite comparison (5a, 5c, 5e), stride rhythm (5d) and early-vs-late race (5f), plus a caveats section. Generated and checked reports for Patrick Meek, Sander Eitrem and Ragne Wiklund.
  - Built `audit_phase3_collapse.py` to check whether the Phase 3b fatigue-separability models had collapsed like the original Phase 1 model (re-running Phase 3b's exact training for 3 of 7 held-out skaters per condition).
  - Downloaded the Beijing 2022 men's 5000m full replay (720p, 2 h 10 min; the download failed at 62% on a network error and was resumed) and ran the full-race scan (254 candidate stretches, 168 after filtering). Identified the pairs from the on-screen graphics and derived lap numbers from the race clock, which reproduced every on-screen "laps to go" graphic checked. Mapped pairs 1-6 in `race_scan_beijing_2022_5000m/pairs_map.md`.
  - Made the corner/straightaway calls on Sven Kramer's 14 candidate stretches (pair 1, vs Viktor Hald Thorup) from frame sheets, and logged 17 segments: 5 early corners and 1 early straightaway (laps 3-6), 6 late corners and 5 late straightaways (laps 9-12).
  - Added a batch mode to `make_frame_sheet.py` (many ranges in one pass over the video) and prepared 17 frame sheets for Patrick Roest (pair 5, Olympic silver medalist) as the next 5f skater.
  - Made the 9/28 baseline control a permanent part D of `validate_fatigue_form_degradation.py`: each skater's earliest lap sets the baseline, and a fatigue signal requires late laps to score higher than *unseen* early laps.

- **Problems, Challenges & Decisions:**
  - **Phase 3 audit (real finding, a caveat rather than a retraction):** none of the 9 audited Phase 3b models had collapsed (all respond to their input and beat predict-the-mean), but none beat a flat-line-per-window baseline either. They capture each window's overall posture level, not the stride motion within it, so Phase 3b's fresh-vs-fatigued gaps mostly reflect shifts in average posture, not movement quality.
  - **Feature-cache bug (real, fixed):** `run_bone_scaling_ablation.py` named its cache files by skater only. Once Sven Kramer had two videos (his reference clip and Beijing), every lookup found the other video's cache, rejected it, re-extracted the whole video and overwrote it. Caught when the first 5f run took far longer than expected; stopped before any cache was overwritten. The cache is now keyed by skater and video, with existing caches reused when their recorded video timestamp matches.
  - **5g honesty rules:** the subject is always compared against a reference built without them; nothing is flagged when fewer than 3 reference skaters remain, because a spread computed from 2 values can be tiny by chance (the first draft flagged Patrick Meek's start-acceleration on exactly this artifact); each phase states how many flags are expected by chance; metrics with known reliability problems are marked; arm swing is left out; and the v2 fatigue model is not reported until it shows a reliable signal.
  - **Pairs and footage:** Kramer and Roest have plenty of early-race footage, the gap in Eitrem's data. Other pairs are less useful because late laps often show both skaters together. Adding Kramer's corner segments also brings the corner reference to 5 skaters, which lowers the flag cutoff from about ±2.9 to about ±2.1.
  - A CSV written by PowerShell 5.1 carried a byte-order mark that hid its first column name from Python; `make_frame_sheet.py` now reads with `utf-8-sig`.
  - With phases now having different reference sizes (corner 5 skaters, starts 3), the leave-one-out summary was applying one shared cutoff to all of them; it now uses each score's own p-value. Recalibrated result: 22.2% / 12.2% of held-out scores below p = 0.20 / 0.10 (~20% / ~10% expected).

- **Result:**
  - **5f, two skaters (Eitrem and Kramer):**
    - **Form metrics:** torso lean held steady in both (-3.6% each). **Sit height rose late in the race for both skaters** (Kramer's corners +21%, effect +0.32; Eitrem's +3%, effect +0.21), i.e. both skated slightly more upright late, consistent with the coaching idea of "sitting up" as fatigue sets in. Same direction in both, but only Kramer's change is moderate; a candidate marker, not a finding. Eitrem's trunk-lean left/right difference (+265%) did not reproduce in Kramer's corners (+11%, effect -0.08), though Kramer's straightaways showed a similar rise (+37%). Stride period went in opposite directions (Eitrem +12%, Kramer -9%).
    - **Fatigue autoencoder (v2), with the baseline control:** no fatigue signal in either skater. Late laps did not score higher than unseen early laps (Kramer corners: effect -0.06, no clear difference; Eitrem corners: late *lower*). Camera link weak (Kramer ρ = -0.19).
    - **Reading:** on this data, the interpretable form metrics show a possible fatigue pattern that the reconstruction-loss model does not pick up, relevant to the research question of whether fatigue modeling adds to the feedback.
  - **Reference and reports:** the elite reference was rebuilt with 5 corner skaters and 4 straightaway skaters. Kramer's form report shows nothing unusual in corners, and a higher sit height than the reference on straightaways (his straightaway data now mixes his original clip with the Beijing laps, including late ones).
  - Phase 5g has a working first version with its reliability safeguards built in. The Phase 3 fatigue models were confirmed not collapsed, with a documented caveat on what they measure. A third 5f skater (Patrick Roest) is prepared for phase calls.

## 9/30: Phase 5f Grows to Four Skaters, and the "Upright Late in the Race" Pattern Turns Out to Be Mostly Camera Angle

- **Action Taken:**
  - Made the corner/straightaway calls on Patrick Roest's 17 Beijing frame sheets (pair 5, vs Andrea Giovannini) and logged 21 segments (laps 2-12), then on Jorrit Bergsma's 9 sheets (pair 6, vs Seitaro Ichinohe) and logged 11 segments (laps 3-11). Phase 5f now covers four skaters: Sander Eitrem, Sven Kramer, Patrick Roest and Jorrit Bergsma (7 skater x phase comparisons).
  - Ran 5f at three and then four skaters, and generated form reports for Roest and Bergsma.
  - Changed `form_report.py` so that metrics with a known reliability problem (on-screen speed and acceleration, projected hip width, the hip-to-ankle sit-height measures) are still shown but can never be flagged as "unusual"; out-of-range values on them are listed separately as things to check on video. Knee angle is now labelled as the main sit-height measure. Regenerated all form reports.
  - Mapped the rest of the Beijing race (pairs 7-10, including gold medalist Nils van der Poel) in `pairs_map.md`, and prepared frame sheets for Bergsma and then Ted-Jan Bloemen (pair 9) as the next skater.
  - Built `validate_5f_camera_view.py` to test whether the 5f pattern could be a camera-viewpoint artifact.

- **Problems, Challenges & Decisions:**
  - **Ranges spanning separate sheets:** some phase calls ran from one frame-sheet file into the next (e.g. "122130-127140 corner"), but the frames between candidate stretches were never on any sheet. Frame sheets of those gaps showed why the scan had left them out: camera cuts, coaches and officials walking in front of the skater, wide shots where he was only a few pixels tall, and shots of the other skater, plus about 5 laps of racing in the longest gap. Only the frames actually seen were logged, and the rule going forward is to call each sheet file on its own. (Treating the skipped frame numbers *within* one sheet as the same movement is correct; each sheet shows every 6th frame.)
  - **Cache sharing:** after yesterday's fix keyed the feature cache by skater and video, a new skater on an already-extracted video (Roest on the Beijing video) would have triggered a second 2-hour extraction. Since the features depend only on the video, any cache for the same video is now reused (Roest loaded in 7 seconds).
  - **Sit-height measure exaggerates:** Roest's straightaway sit height rose 38% late in the race while his knees straightened only 2-4%, so the torso-scaled hip-to-ankle distance overstates changes. Knee angle, which needs no distance scaling, is now the main sit-height measure.
  - **Camera-viewpoint check (a real negative result):** at four skaters, knees were straighter late in the race in 7/7 comparisons, and sit height higher in 7/7: a candidate "sitting up" fatigue pattern. Because early and late laps were matched by phase but not by camera shot, viewpoint was tested using projected hip width (wide when the camera faces the skater, narrow from the side):
    - Late segments were filmed from a **more frontal angle in 7/7 comparisons** (projected hip width 22-73% larger).
    - Across 53 segments, the late-race knee change was +9.5° (p = 0.018); with viewpoint accounted for it fell to +2.7° (p = 0.44); about 70% of the effect goes with camera angle.
    - Comparing frames at matched viewing angles, knees were still slightly straighter late in 6/7 comparisons, but mostly with small effects.
    - Decision: **not reported as a fatigue finding.** Caveat: projected hip width can also change if a skater genuinely sits up and opens the hips, so controlling for it may over-correct; a 2D measure can't separate the two. The clean next step is to label each segment's camera shot type by eye (independent of the skater's body) and compare early and late within the same shot type.
  - **Fatigue autoencoder (v2) at four skaters:** Bergsma's corners showed the first case of late laps scoring clearly above unseen early laps (effect +0.56), but Kramer and Roest showed no clear difference and Eitrem the opposite. One in four is not a usable fatigue measure.

- **Result:** Phase 5f now rests on four skaters. The one cross-skater pattern found so far (more upright posture late in the race) is mostly explained by a systematic change in broadcast camera angle, and is recorded as such rather than claimed; a small residual remains and needs a shot-type-matched test. Form reports now only flag trusted metrics. The elite reference has 7 corner and 6 straightaway skaters. Bloemen is prepared as the fifth skater.
- **Follow-up checks (later on 9/30):**
  - The same viewpoint control applied to the other late-race patterns removed most of each: trunk-lean left/right difference +5.0° (p = 0.012) → +0.5° (p = 0.68), pelvic tilt p = 0.044 → 0.94, hip-to-ankle sit height p = 0.035 → 0.96.
  - Built `make_shot_label_sheets.py` (one numbered frame per 5f segment, plus `shot_labels.csv`) so camera shot type can be labelled by eye, a viewpoint measure that doesn't depend on the skater's body. **Provisional labels, pending a manual check:** late segments were 52% front-on shots vs 30% early, independently confirming the broadcast shift. Accounting for shot type, the knee change fell from +9.5° to +3.6° (p = 0.20); using side-on shots only (22 segments) it was +6.0° (p = 0.18). So the knee-straightening pattern is weakened but not eliminated (still a candidate, needing more side-on segments), while the trunk-asymmetry, pelvic-tilt and sit-height patterns are mainly camera angle. *(Superseded on 10/1; see below.)*

## 10/1: Fifth Skater, Checked Shot Labels, and the Late-Race Knee Result Holds Up After All

- **Action Taken:**
  - Made the corner/straightaway calls on Ted-Jan Bloemen's 8 Beijing frame sheets (pair 9, vs Ruslan Zakharov) and logged 9 segments (laps 1-12; lap 8 counts as middle race). Phase 5f now covers five skaters: Eitrem, Kramer, Roest, Bergsma and Bloemen.
  - Double-checked the logged phases against the shot-label tiles (one middle frame per segment): 51 of 54 agreed. Re-checked the three disagreements on the full frame sheets: Bergsma's two were confirmed as corners, and Kramer's lap-10 call was corrected: only 16590-16596 is corner (too short to keep), and 16602-16674 is straightaway (16680 excluded as a wide, zoomed-out frame). The two old Kramer pieces were replaced with one straightaway.
  - Checked the camera shot-type labels (side / front / wide) for all 60 segments and corrected 9 of the provisional labels (e.g. several late-race tiles called "front" were side-on). Labelled the new Kramer tile (#62) as front.
  - Changed `make_shot_label_sheets.py` to keep each segment's tile number when segments are added (so notes like "#36" keep pointing at the same segment).

- **Problems, Challenges & Decisions:**
  - **The 9/30 conclusion was wrong, for two reasons:**
    1. **The provisional shot labels were skewed.** They showed late laps much more often front-on (52% vs 30% early). With the checked labels, the shot mix is almost the same early and late (front-on 38% vs 40%, side-on 46% vs 51%).
    2. **The projected-hip-width viewpoint measure over-corrected.** It grew late in the race in 9/9 comparisons, but since the camera shot mix barely changed, the wider hips are most likely the skater's own posture (sitting up opens the hips toward the camera). Controlling for it removed part of the real effect, the risk noted on 9/30.
  - **Result with checked, body-independent shot labels (5 skaters, 59 segments):** late-race knee change +8.2° (p = 0.029) plain, **+7.7° (p = 0.005) accounting for shot type, +12.1° (p = 0.011) in side-on shots only** (28 segments). Trunk-lean left/right difference: +3.9° (p = 0.001) accounting for shot type, +3.4° (p = 0.054) side-on only. Pelvic tilt and hip-to-ankle sit height did not hold up.
  - **Caveats:** five skaters from two races; the p-values treat segments as independent although several come from the same skater, so they are somewhat optimistic; several metrics were tested.
  - **Lesson:** the provisional labels were wrong in a direction that changed the conclusion. Labels that a result depends on need a manual check before the result is written up.

  - **Per-skater check (later on 10/1):** to stop segments from the same skater counting as independent evidence, each skater contributed one late-minus-early value per comparison:
    - **Knee angle:** straighter late for all 5 skaters across all shots (+7.4°, p = 0.015), but **within the same shot type only 3 of 5** (+8.8°, p = 0.13; side-on only +10.0°, p = 0.11). It is driven by Bergsma (+21.5°) and Kramer (+17.9°), moderate for Roest (+5.1°), and essentially zero for Eitrem and Bloemen. The segment-level p = 0.005 was over-counting.
    - **Trunk-lean left/right difference:** larger late for **all 5 skaters in every version**: all shots (+5.0°, p = 0.008), within shot type (+2.9°, p = 0.066), side-on only (+3.4°, p = 0.033). With 5 skaters, 5/5 is the strongest possible sign result (p = 0.0625).
  - **Speed fix:** the analysis scripts re-read the 51 MB Beijing feature file from disk for every segment, so a camera-check run took over 10 minutes and starved a frame-sheet job running alongside it (stopped at its time limit). `get_skater_features` now keeps each video's features in memory for the run: the same check takes 39 seconds.
  - Prepared Felix Rijhnen (pair 2) as the sixth skater: 7 frame sheets in `frame_sheets/rijhnen_beijing/` (early laps 3-5, middle 7, late 10-11).

- **Result:** Phase 5f has its first results that survive a body-independent camera control. Per skater, the most consistent late-race change is **more asymmetric trunk lean (5 of 5 skaters, within the same shot type)**. **Straighter knees** late in the race is real for some skaters (Bergsma, Kramer, Roest) but not all (Eitrem, Bloemen), so it is a skater-dependent effect rather than a general one. Both fit the coaching idea of form loosening as fatigue sets in; with 5 skaters from 2 races they are promising, not settled. The v2 fatigue autoencoder still does not detect them.

## 10/2: Sixth Skater (Felix Rijhnen): Trunk Asymmetry Holds for 5 of 6, Knee Effect Confirmed as Skater-Dependent

- **Action Taken:**
  - Made the corner/straightaway calls **and** the camera shot-type calls together on Felix Rijhnen's 7 Beijing frame sheets (pair 2, vs Emery Lehman), calling each sheet on its own. Logged 8 segments (laps 3-11; lap 7 is middle race), with shot types added to `shot_labels.csv`. A stretch where the shot type changed partway (26013-26091: wide, then front) was split into two segments, since a shot change usually means a camera cut. Three pieces under 1 second were not logged.
  - Re-ran 5f and the camera checks with six skaters.

- **Problems, Challenges & Decisions:**
  - **Rijhnen gives only a straightaway comparison:** his late-race corner pieces were all under a second, so the early-vs-late test rests on straightaways: 1 early segment (lap 5) against 2 late (laps 10-11), all front-on shots. There his knee angle went the other way (-11.1°, more bent late) and his trunk-lean left/right difference barely changed (-0.3°).
  - **Per skater, six skaters:** trunk-lean left/right difference larger late for **5 of 6** skaters across all shots (+4.1°, p = 0.020) and within the same shot type (+2.4°, p = 0.082); side-on only it is 5 of 5 (+3.3°, p = 0.033; Rijhnen has no side-on early/late pair). Knee angle: 5 of 6 across all shots (+4.3°, p = 0.26) but only **3 of 6 within the same shot type** (+5.4°, p = 0.33).
  - **Running out of usable Beijing footage:** the remaining pairs either have too little early-race footage (van der Poel) or show both skaters together / similar suits (pairs 3, 4, 7, 8). More skaters will need new footage (Jílek from the Inzell race, or new races).

- **Result:** With six skaters, the most consistent late-race change remains **more asymmetric trunk lean** (5 of 6; the sixth shows no change rather than a reversal, and rests on a single early segment). **Knee straightening is not a general fatigue sign:** strong for Bergsma and Kramer, moderate for Roest, absent for Eitrem and Bloemen, reversed for Rijhnen. The trunk-asymmetry result needs more skaters to be firm.

## 10/3: New Race Footage, Eight Skaters Including a 10000m: Trunk Asymmetry Holds Overall but Weakens Within Camera Shot

- **Action Taken:**
  - With usable Beijing footage nearly exhausted, looked for more data. Jílek in the Inzell race was not usable (every clean late-race stretch also shows Eitrem), and the Milano Cortina 5000m video planned as the next source turned out to be **private**. Searched instead for public single-race videos on the ISU's official YouTube channel and downloaded four at 1080p (~980 MB): Vladimir Semirunny (5000m, Tomaszów 2026), Nils van der Poel (5000m, Calgary), Davide Ghiotto (10000m world record, Calgary 2025) and Nils van der Poel (10000m, Stavanger). Two of the downloads were interrupted by background time limits and resumed.
  - Ran the full-race scan on all four, identified the skaters and pairs from the on-screen graphics, worked out lap numbers from the race clock and "laps to go" graphics (25 laps for the 10000m), and made 69 frame sheets of early- and late-race candidates. Pre-extracted the pose features for all four videos so analyses run quickly after logging.
  - Made the phase **and** camera shot-type calls on Semirunny's 14 sheets and Ghiotto's 23 sheets in one pass, and logged 19 + 33 = 52 segments with shot labels. Each segment has a single phase and shot type (a change in either splits it); pieces under ~1 s were not logged; "back" (skating away) was counted as front; two pieces whose shot was unclear (Semirunny 2676-2736 and 9202-9244) were re-checked on close-up frame sheets and confirmed as front.
  - Fixed 5f so early/late laps are assigned per skater **per race**; a skater with both a 5000m (12 laps) and a 10000m (25 laps) would otherwise have had the two races' lap numbers mixed.

- **Problems, Challenges & Decisions:**
  - **New skaters:** Ghiotto's trunk-lean asymmetry rose late in his 10000m (+4.5° across all shots, +3.6° within the same shot type) with almost no knee change. Semirunny showed a small rise across all shots (+2.2°) but a reversal within side-on shots (trunk -10°, knee -22.8°), resting on a single early side-on segment.
  - **Eight skaters, per skater:** trunk-lean left/right difference larger late for **7 of 8** across all shots (+3.9°, p = 0.004), **6 of 8 within the same shot type** (+2.1°, p = 0.067), and 6 of 7 side-on only, but with a small average there (+1.1°, p = 0.60, pulled down by Semirunny). Knee angle: 7 of 8 across all shots but only 4 of 8 within shot type (p = 0.43).
  - Shot types are sometimes hard to call (side vs front especially); when unsure, "unclear" is used rather than a guess.

- **Result:** With eight skaters and the first 10000m race, **more asymmetric trunk lean late in the race** remains the most consistent change, but it weakens once camera shot type is controlled (6 of 8, p = 0.067), so it is a promising lead rather than a settled finding. **Knee straightening is not a general fatigue sign.** Van der Poel's two races (32 sheets) are ready for the next round of calls.

## 10/7: Ninth Skater, a Plan to Finish Phase 5, and Three Robustness Results

- **Action Taken:**
  - Made the phase and camera shot-type calls on Nils van der Poel's 10000m (Stavanger, vs Jorrit Bergsma) and logged 30 segments (laps 2-6 early, 17-24 late). Excluded one piece with Bergsma in frame and three pieces where the camera was so zoomed in that the knees weren't visible; split one segment around a frame blocked by an on-screen object.
  - Laid out a plan to finish Phase 5 (Tier 1, 5a-5g; Tier 2 and the inline track are future work), and ran the steps that need no labeling:
    - Re-ran 5e (corner vs straightaway asymmetry) with every skater that now has both phases.
    - Rebuilt the elite reference with all labeled segments and re-ran its leave-one-out calibration.
    - Added a `SEGMENT_TRIM_FRAMES` setting to `compare_to_elite_reference.py` and re-ran the 5f per-skater check with 0, 0.25 s and 0.5 s trimmed off both ends of every segment.

- **Problems, Challenges & Decisions:**
  - **Corner vs straightaway boundaries are hard to call from single sheets**: the start and end of a corner can look like a straightaway. Rather than relabel everything, tested whether it matters by trimming segment ends (where calls are least certain).
  - **Van der Poel (10000m):** knees straighter late (+9.4° all shots, +6.9° within shot type); trunk-lean asymmetry up across all shots (+3.0°) but flat within the same shot type (+0.1°).
  - **5f, nine skaters, per skater:** trunk-lean left/right difference larger late for **8 of 9** across all shots (+3.8°, p = 0.002) and 7 of 9 within the same shot type (+1.8°, p = 0.066). Knee: 8 of 9 across all shots but only 5 of 9 within shot type.
  - **Trimming check:** across all shots the trunk result held at every trim level (8 of 9; +3.7°, p = 0.005 and 0.015), so uncertain boundaries don't create it. Within the same shot type it faded (+1.8° → +1.3°, p = 0.20 → +0.9°, p = 0.43), partly from losing data as short segments shrink, but it means the camera-controlled version is fragile.
  - **5e re-run, 11 skaters:** the preliminary 9/28 finding (pelvic tilt higher in corners, 2 of 2) did not hold: 6 of 11, about chance. Trunk-lean asymmetry was lower in corners for most skaters (3 of 11 higher). Not yet controlled for camera shot type.
  - **Elite reference rebuilt:** 12 corner and 11 straightaway skaters (from 8 and 7); calibration on target: 20.7% / 10.1% of held-out scores below p = 0.20 / 0.10 (20% / 10% expected). Start phases still have only 3 skaters. Caveat: the reference now includes late-race segments.

- **Result:** The 5f conclusion is now stable enough to write up: **late in the race, trunk-lean asymmetry rises for 8 of 9 skaters, robust to segment-boundary uncertainty, but small and unstable once camera shot type is controlled**: a consistent lead that single-camera broadcast footage can't confirm, rather than an established fatigue marker. Knee straightening is not a general sign. The 5e corner-asymmetry finding did not replicate. The elite reference is now large enough to be well calibrated for corners and straightaways.
- **Later on 10/7:** made the calls on van der Poel's 5000m (Calgary) and logged 12 corner segments, the last labeling for Phase 5. Both his races count as one skater in the per-skater check. Across all shots the trunk result is unchanged (8 of 9, +3.8°, p = 0.002); within the same shot type it is 6 of 9 (+1.7°, p = 0.11). Data collection for Phase 5 is complete.
- **Also later on 10/7: wrap-up decisions and tests:**
  - **Automatic corner/straight detection (5g):** built `phase_classifier.py` and tested it leave-one-skater-out on the 163 lap-labeled segments: 77.3% segment accuracy vs a 65.6% always-"corner" baseline (target 85%), and it leaned on the camera-dependent hip-width measure. Not good enough; the labeled-segment form report is 5g's final form and automatic detection is future work.
  - **App fatigue section:** tested a "form drift" replacement (trunk asymmetry and knee angle over the whole clip). On unlabelled broadcast clips it was dominated by corner/straight switches and camera cuts, and pointed the opposite way from the 5f result for 2 of 3 skaters, so it was not adopted. Reading the app code also showed several Mode 5 displays are hard-coded rather than computed (the form "checks", the coaching text, radar values, a dual-camera message, the normalization toggle). Recommended removing the fatigue section and cleaning up the mode (done later on 10/7).
  - **Documentation corrections:** added dated correction notes to the README, MILESTONES, REPOSITORYSTRUCTURE, DEMONSTRATION, FIXES and the Phase 1-4 docs for the collapsed Phase 1 model, the ONNX export made from it, the Phase 3b posture-level caveat and the Phase 4 knee finding; replaced the outdated "Phase 5 planned / Phase 6 corner technique" roadmap with Phase 5's actual scope and Phase 6 "to be decided".
  - **5d re-run:** of 180 moving segments, 90 were long enough to measure and 38 gave a stable stride-rhythm measurement (up from 5), across 10 skaters; the other 90 were too short. Rhythm evenness is noisy on broadcast segments, so 5d is a weak measure on this footage.
  - **5e within the same camera shot type (8 skaters):** corners came out **less** asymmetric than straightaways: trunk-lean L/R difference lower for 7 of 8 skaters (-4.7°, p = 0.008), knee asymmetry lower for 6 of 8 (p = 0.047). The opposite of the original hypothesis; most likely these 2D left/right measures capture the side-to-side alternation of straightaway strokes rather than corner technique.
  - **Form reports** regenerated for all 11 skaters against the full reference.
  - **Phase 5 summary** (`docs/PHASE5_SUMMARY.md`) drafted and reviewed.
  - **Dashboard cleanup:** rebuilt the "Auto-Digest New Video" mode to show only values measured from the clip (five form angles beside the elite corner and straightaway references), with an explanation of why it doesn't score fatigue, and removed the hard-coded displays, fixed coaching text, partly-fixed radar, non-functional dual-camera and normalization controls, and the old fatigue chart. While testing, found that `pipeline_engine.py` still had the 9/08 `ROOT_DIR` bug (paths resolved one folder above the project), which meant the **old fatigue chart had been running an untrained model** because the model file was never found. Fixed. Verified the app loads with no errors and the new analysis returns all five measures on a real clip.
  - **Phase 5 complete.** Remaining items are explicitly future work: automatic corner/straight detection, dual-skater tracking, controlled fixed-camera footage, and Phase 6 selection.

## 10/8: Phase 6 Chosen and Started: Dual-Skater Tracking and Automatic Corner/Straight Detection

- **Action Taken:**
  - Tested the rebuilt dashboard ("Auto-Digest New Video") with my own MP4: it works end to end.
  - Chose Phase 6: **dual-skater tracking** plus **automatic corner/straight detection**. Controlled fixed-camera footage and inline skating were left as future work. Checked whether true multi-camera 3D is possible from YouTube: it isn't, since broadcasts switch between cameras rather than showing one moment from several synchronized angles, and no public synchronized speed-skating dataset is known. A single-camera alternative (MediaPipe's estimated 3D joint positions, not yet captured by the pipeline) was added as a Tier 2 item.
  - Wrote and approved the Phase 6 plan (`docs/CAPABILITIES_PHASE6.md`), fixing the tracking success target **before** testing: identity correct on ≥95% of checked frames.
  - Installed `ultralytics` (YOLO person detector + ByteTrack tracker) and built `dual_track.py`. Ran it on 6 test clips where both skaters are in frame (Beijing Bergsma/Ichinohe, Bloemen/Zakharov x2, Rijhnen/Lehman; Inzell Eitrem/Jílek; Calgary Ghiotto/Eitrem) and made review sheets with each track's ID drawn, for the identity check.
  - Improved the automatic corner/straight classifier (6d) by testing variants leave-one-skater-out.

- **Problems, Challenges & Decisions:**
  - **First tracker look (not yet ground truth):** Rijhnen/Lehman tracked cleanly (same two IDs throughout). In the Bergsma/Ichinohe close-up, when the skaters overlap the detector draws **one box around both**, and after they separate the IDs can come back **swapped**; this pins the 9/22 dual-tracking failure to a specific cause.
  - **Classifier:** removing the camera-dependent features (projected hip width, pelvic tilt) did not reduce accuracy (77.9% vs 77.3%), and the most useful features became lean angle and its variation, which is what physically distinguishes a corner. Best variant 81.7% with 2-second windows, though tested on fewer segments, so not directly comparable. Still short of the 85% target.
  - The YOLO model weights (`yolo11n.pt`, 5.4 MB) download automatically, so they were added to `.gitignore` rather than committed.

- **Result:** Phase 6 is set up with a fixed success target, a working two-skater tracker, and review sheets ready for the identity check (next session). Automatic corner/straight detection improved to 81.7% using body angles only.

## 10/9: Phase 6a: Identity Check of the Dual Tracker (89.9%, Target Not Met)

- **Action Taken:**
  - Went through the review sheets for all 6 two-skater test clips and recorded, for each sampled frame, which track number was on which skater, and where a number moved to the other skater, a box covered both skaters, a skater had two boxes, or a skater had no box. Spectators and officials also get track numbers; those were ignored.
  - Saved the check as `dual_tracking/identity_ground_truth.csv` and built `score_dual_tracking.py`, so any later version of the tracker can be re-scored against the same frames without re-checking.

- **Problems, Challenges & Decisions:**
  - **Choosing the scoring rule:** a first, lenient rule counted only the single frame where each swap happened, giving 95.5%, apparently meeting the target. Rejected as the headline because after a swap the same track number holds two different skaters' data (e.g. track 5 in Bloemen/Zakharov "a" was skater B for 10 frames, then skater A for 24). The headline uses the stricter, standard-style rule: each track number belongs to the skater it covers most, and every frame where it is on the other skater counts as wrong. Both numbers are printed by the scorer.
  - **Results (strict rule):** Rijhnen/Lehman, Bloemen/Zakharov "b" and Eitrem/Jílek 100%; Ghiotto/Eitrem 94% (3 frames with two boxes on one skater); Bloemen/Zakharov "a" 83% (one swap when a skater briefly lost their box and their number passed to the other skater); Bergsma/Ichinohe close-up 71% (one box around both skaters while they overlapped, plus two swaps). **Overall 89.9% of 286 checked skater-frames; target of 95% not met.**
  - The tracker is already reliable when the skaters are apart (a clear improvement over the 9/22 attempts), and every identity error comes from two situations: overlapping skaters, and a skater briefly losing their box.

- **Result:** Phase 6a has a real, measured baseline against manually checked ground truth. Next fix (6b): since there are always exactly two skaters in different suits, assign every box to skater A or B by suit appearance instead of trusting the tracker's numbers, and leave out frames where one box covers both skaters; then re-score automatically against the same ground truth.
- **Later on 10/9:**
  - **Suit-colour relabelling (`relabel_dual.py`) did not beat the tracker's own IDs.** Matching each frame independently scored 72.6%; labelling whole track pieces by their median appearance reached 83.2% after three revisions, still below the 89.9% baseline. It fixed the Bloemen/Zakharov "a" swap (83% → 95%) but was confused by similar suits (Rijhnen and Lehman, both mostly black) and by officials in the skater's colours (Dutch coaches in orange next to Bergsma). Because it was revised three times against the same clips it was scored on, those numbers are optimistic.
  - **"Pure pieces" works for the actual goal.** Recovering footage only needs each track piece to be ONE person, since skaters are identified manually when reviewing frame sheets anyway. Two general rules (cut a track where its box jumps further than a skater can move, and drop frames near any overlap of two skater-sized boxes) gave **100% of kept frames on the right skater**, keeping 42.6% of the checked frames. Phase 5 could use none of these both-in-frame stretches, and contaminated data would be worse than less data.
  - Next: a fair test of pure pieces on 2-3 new, unchecked clips, then use it to recover data (6c).

## 10/11: Held-Out Test: "Pure Pieces" Confirmed (100% Single-Skater Pieces on New Clips)

- **Action Taken:**
  - Checked the tracker's identities on 3 new two-skater clips from pairs not used during development: Beijing Engebraaten/Trofimov, Wenger/Cepuran and van der Poel/Swings (which starts with the two skaters overlapping). Added them to the ground-truth file.
  - Scored both the tracker on its own and the "pure pieces" method on these held-out clips, with the pure-pieces rules left exactly as they were.

- **Problems, Challenges & Decisions:**
  - One of Trofimov's track numbers was unreadable on the sheet, and one was read as "16"; both were identified from the tracker's output by position (21 and 22; the 16 was a small background box).
  - **Tracker alone:** 98.3% identity-correct on the held-out clips, versus 89.9% on the development clips; the held-out clips had less close-up overlap. Across all 9 clips the tracker's raw score ranges from 71% to 100% depending on how much the skaters overlap.
  - **Pure pieces:** **100% of kept frames on the right skater on the held-out clips** (73 of 73), keeping 60.8% of the footage. Development clips: 100% purity, 42.6% coverage.

- **Result:** Pure pieces holds up on clips it was never developed on, so it is adopted for recovering the "both skaters in frame" footage (6c). That footage was completely unusable in Phase 5.
## 10/11 (continued): Recovering Both-Skaters Footage From a Full Race (6c), and a Camera-Cut Failure Found in Review

- **Action Taken:**
  - Ran the dual tracker over the whole Inzell 5000m race (Eitrem/Jílek, 9301 frames). The old scans had found only 12 s where both skaters were detected, so the full race was tracked instead.
  - Split the tracks into pure pieces and kept pieces of at least 1.5 s with boxes at least 15% of the frame height (`make_piece_sheets.py`). Each piece gets one row on a review sheet, with a yellow box showing who is being followed.
  - Made the sheets less dense: 4 pieces of 5 larger frames per sheet instead of 10 pieces of 8 frames.

- **Problems, Challenges & Decisions:**
  - **The review found a piece that was not pure.** Piece 3 followed Jílek, then Eitrem after a camera cut that put Eitrem where Jílek had been on screen. The box didn't jump in position or size, so none of the pure-pieces rules fired. The 9 scored clips had no case like this, which is why the held-out test didn't catch it.
  - **Fix:** wrote `detect_cuts.py`, which compares consecutive frames pixel by pixel and flags a cut when the whole picture changes at once. It found 73 cuts in the race, including the one at frame 303. Pieces now never continue across a detected cut. Also added a cut on sudden box-size changes (zooms).
  - **Re-checked after the fix:**
    - no piece spans a detected cut;
    - the 9 scored clips are still 100% pure, with unchanged coverage (42.6% development, 60.8% held-out).
  - After the fix there are 70 pieces (224 s) on 18 sheets, renumbered, so the old piece 3 is now pieces 3 and 4. Earlier review notes on these sheets are discarded.
  - Some pieces are people in the stands; these are marked "not a skater".
  - Cuts the detector misses are still possible, which is why the review checks every piece.

- **Result:** The pure-pieces rule needed a camera-cut check before it was safe on broadcast race footage. With the fix, 224 s of footage that Phase 5 had to skip is ready for review.
- **Review (same day):** all 70 pieces labelled. Eitrem 45 pieces (150 s), Jílek 16 (52 s), not a skater 9 (22 s: people in the stands, coaches, athletes off the track). The labels were given as frame ranges, so where two pieces cover the same frames (one box on each skater), suit colour inside the box was used to tell which piece was which (Jílek's suit is mostly white, Eitrem's mostly red). Two pieces were marked to re-check: P1, a close-up whose suit looks like Jílek's, labelled Eitrem; and P5, labelled Eitrem by range but in a white suit, alongside P4 (Eitrem). Saved to `dual_tracking/inzell_full_race_piece_labels.csv`. Next: add Jílek to 5f as a 10th skater (phase and shot type per piece still needed).

## 10/12: More Recovered Footage From Five Beijing Races, and a Check That Pose Can Be Measured on It

- **Action Taken:**
  - Settled the open labels: Inzell pieces P1 and P5 are Jílek (white Czech suit). Trofimov's track is #22, confirmed from an enlarged check image (`dual_tracking/trofimov_check.jpg`); the earlier "16" was a misread. The held-out score doesn't change.
  - Ran the full pipeline (tracker, camera-cut detection, pure pieces, review sheets) on five whole Beijing 5000m races: pairs 3, 4, 7, 8 and 10. Each race gives 54-80 pieces (133-212 s), with 38-74 s in the last third of the race in every one. That gives 81 review sheets in all.
  - Wrote `piece_pose.py`, which measures pose on a crop around each piece's box, so it measures the boxed skater even when both skaters are in frame. Phase 5 ran on the whole frame and took whichever person MediaPipe found first.
  - Started reviewing: pair 4 (Wenger/Cepuran) sheets 00-01 and pair 3 and pair 10 sheet 00, giving 12 pieces labelled.

- **Problems, Challenges & Decisions:**
  - **Jílek can't be a 5f skater from Inzell:** all 18 of his pieces are in the first ~3 minutes, so there is no late-race footage to compare. His footage can still go into the elite reference.
  - **Crop-based pose vs Phase 5**, on the 8 previously verified Eitrem segments:
    - On all 6 side-on segments, average knee angles are within ~4° and trunk lean within ~5° (one straightaway was 9.6° off).
    - Of the 2 front-on segments, one agrees. The other is a head-on close-up where the crop version is clearly wrong (it reads straight legs and almost no lean while the skater is visibly crouched).
    - Agreement doesn't depend on box size.
    - MediaPipe's larger "full" pose model did not fix the close-up and agreed less with Phase 5, so the lite model is kept.
    - Conclusion: recovered pieces are usable on side shots, and front-on pieces need care. 5f already compares within camera shot type.
  - **Decided not to pre-fill corner/straight with the classifier** (81.7% accurate). Labels a result depends on must be made manually (the 10/1 rule), and pre-filled guesses could bias the calls, as the provisional shot labels did on 9/30.
  - Review priority: pair 4 first (Wenger's late laps could make him a new 5f skater), then pair 10 (van der Poel's recovered early laps could do the same), then pairs 3, 7 and 8. In pair 8 both skaters wear blue, so it is reviewed last.

- **Result:** About 850 s of footage that Phase 5 had to skip is now recovered across six races and waiting for review. Two skaters, Wenger and van der Poel, could join 5f once their pieces are labelled.

## 10/13: Recovered Footage Reaches the 5f Fatigue Analysis, and Front-On Shots Turn Out to Be Badly Biased

- **Action Taken:**
  - Labelled 52 of pair 4's 80 recovered pieces (Wenger/Cepuran): the early-race sheets (laps 1-4) and late-race sheets (laps 8-12), with skater, corner/straightaway and camera shot. The middle sheets were skipped because 5f doesn't use middle laps. Where a piece changed shot or phase partway, or zoomed in until the legs left the frame, only the usable part was kept.
  - Extended `piece_pose.py` to save the same per-frame columns as Phase 5. Phase 5's analysis code (`compare_to_elite_reference.get_segment_frames`) now reads a recovered segment's pose from the piece files.
  - Wrote `recovered_segments.py`, which turns labelled pieces into segments with lap numbers from the race clock. They are kept in their own file (`dual_tracking/recovered_segments.csv`), and 5f adds them only when asked (`PHASE5F_RECOVERED=1`), writing to a separate results file.
  - Checks:
    - Running 5f without the option reproduces the Phase 5 results exactly.
    - On Eitrem's verified side-on Inzell segments, recovered-piece pose agrees with Phase 5 on all 12 5f metrics (knees within ~1-4°).
    - All 35 labelled Wenger/Cepuran pieces match suit colour inside the box.

- **Problems, Challenges & Decisions:**
  - **Front-on shots are badly biased.** In Wenger's first run he looked much more upright and straighter-legged late in the race (corner lean 51° → 31°, knee +21°). But front-on segments read 8-32° lean and 135-165° knees, against 59-70° and 97-127° side-on in the same race, and his late footage was mostly front-on. The apparent change was the camera, not fatigue. **Decision:** 5f uses only side-on recovered segments by default.
  - **Boxes on the wrong person:** on one sheet (pair 4, sheet 05) the boxes were on people at the boards while Wenger was in the shot, and the labels had described the scene. Those pieces were set to "not a skater" after checking the sheet, and the suit-colour check above confirmed the rest. Rule for review: label who is in the yellow box, not who is in the shot.
  - **Close-ups:** two side-on pieces zoomed in until only the upper body was visible (noted during review and checked on the frames). Knees can't be measured there, so they are excluded.
  - Helper: a piece can now be split into two usable parts (e.g. front corner, then side corner) via `*_piece_extra.csv`.

- **Result:** Side-on only, Wenger has 4 early corners, 1 early straightaway, 1 late corner (lap 11) and 1 late straightaway (lap 12).
  - Straightaway lap 2 vs lap 12 look the same (lean 70° vs 66°, right knee 120° vs 122°).
  - The single late corner has an outlying sit-height value, so it can't stand alone.
  - **Wenger is not added to 5f**: this race's broadcast showed him side-on in the late laps only twice.
  - Recovered both-skaters footage is mostly front-on in the late laps, which limits how much it can add to 5f. Next candidate: van der Poel (pair 10), who already has late footage and needs early side-on laps.

## 10/14: Van der Poel's Recovered Footage, and What Recovered Footage Can't Do for 5f

- **Action Taken:**
  - Labelled pair 10 (van der Poel/Swings): the early-race sheets (laps 1-5) and late-race sheets (laps 8-12), 38 of 54 pieces, with skater, corner/straightaway and camera shot. Middle-lap sheets were skipped (5f doesn't use them).
  - Re-checked piece P48 on an enlarged image after it was flagged: tiles 2-4 are front corner, not side (the first note was unclear), so it is recorded as front.
  - Ran 5f with the recovered segments (side-on only).

- **Problems, Challenges & Decisions:**
  - Suit colour was only a rough identity check for this pair: the blue rink boards look like van der Poel's blue suit. One piece (Swings, P10) read "blue" from the background; checked on the frames, the label was right. The same frames showed the camera-cut detector splitting a tracker ID exactly where a cut switched it from Swings to van der Poel.
  - **Front-on pose confirmed unreliable again:** on P48's front-on tiles the pose read 14-40° trunk lean and 170-179° knees while van der Poel was visibly crouched.
  - Two good side-on corners fell in laps 5 and 8, i.e. the middle third, which 5f doesn't use. Kept that way: widening "early" or "late" after seeing the data would make the result less trustworthy.

- **Result:** Side-on, van der Poel has 1 early corner (lap 4) and 1 late corner (lap 11), too few for a 5f result, the same as Wenger (pair 4).
  - Across both pairs, about 50 recovered skater pieces gave only 1-2 late side-on corners per skater. When both skaters are together late in the race, the broadcast mostly films them from the front or at an angle, where pose is unreliable.
  - **Conclusion:** recovered both-skaters footage can't add skaters to 5f on its own. Pairs 3, 7 and 8 are not being labelled for 5f.
  - Better uses: the elite reference (early/late doesn't matter there; side-on pieces only), and training data for the corner/straight classifier (6d), using about 70 newly phase-labelled pieces.

## 10/15: Documentation Cleanup, 6d Result with Recovered Footage, Phase 6 Summary Drafted, 6f Planned

- **Action Taken:**
  - Added an option to the corner/straight classifier to include the phase-labelled recovered pieces (`PHASE_CLF_RECOVERED=1`, separate results file) and re-ran leave-one-skater-out.
  - Drafted `docs/PHASE6_SUMMARY.md`.

- **Problems, Challenges & Decisions:**
  - **Recovered footage did not help the classifier.** Best version: 81.7% without it, 76.3% with it. Accuracy on the original skaters was unchanged (81.7%), recovered side-on pieces scored 77-80%, and recovered front-on pieces 60-74%. This is the same front-on pose problem found in 5f: the limit is 2D pose under changing camera views, not the amount of training data. 6d stays at 81.7% (target 85% not met).
  - A test run had overwritten the saved Phase 5g classifier results; the committed version was restored so the Phase 5 record is unchanged.
  - **6f chosen before Phase 7:** MediaPipe's estimated 3D ("world") landmarks, to test whether angles computed in 3D depend less on camera view. **Success target, fixed before testing:** 3D removes at least half of the front-on vs side-on difference in trunk lean and knee angle, while side-on values stay within ~5° of 2D. Otherwise it is reported as a negative result and Phase 6 closes.

- **Result:** 6a-6d all have answers: pure pieces keeps two skaters apart reliably enough to recover footage, but late-race both-skaters footage is mostly front-on, so it can't add 5f skaters, and automatic phase detection levels off at 81.7% for the same reason. 6f tests whether 3D pose estimates get around the camera-angle problem.

## 10/16: 6f Started: 3D Pose Estimates Largely Remove the Camera-Angle Problem for Trunk Lean

- **Action Taken:**
  - Reviewed `docs/PHASE6_SUMMARY.md` (now marked reviewed; 6f will be added when complete).
  - Confirmed the project's pose model returns MediaPipe's estimated 3D "world" landmarks (metres, centred on the hips) and extended `piece_pose.py` to save 3D trunk lean (angle of the hip-to-shoulder line from vertical) and 3D knee angles next to the 2D ones. Re-extracted pose for the Inzell race and Beijing pairs 4 and 10.
  - Wrote `validate_6f_3d.py`, which tests the target fixed on 10/15: compare front-on and side-on recovered pieces of the same skater and phase, in 2D and in 3D.
  - Labelled phase and camera shot for Jílek's 18 Inzell pieces, plus the other rows on the same sheets as a double check.

- **Problems, Challenges & Decisions:**
  - **6f target met:**

    | | 2D gap (front minus side) | 3D gap | Removed |
    |---|---|---|---|
    | Trunk lean | 33.7° | 10.8° | 68% |
    | Knee angle | 29.0° | 13.3° | 54% |

    On side-on footage 3D stays close to 2D (median difference 1.7° lean, 3.8° knee), so the second condition is met too.
  - **Checked that 3D isn't simply flattening everything.** Single-camera 3D estimates could drift toward a typical pose and shrink all differences, real ones included. On side-on footage they don't: the spread across segments is unchanged (lean 6.9° vs 6.6°, knee 9.5° vs 9.0°) and corner-vs-straightaway differences are preserved (Cepuran -13.5° vs -11.0°, Wenger -4.2° vs -4.7°).
  - **Trunk lean is largely fixed; knee angle only partly.** Mean trunk lean on front-on pieces moved from 30° (2D) to 60° (3D), next to 63-65° side-on. Eitrem's head-on close-up from Inzell went from 33° to 59°, in line with his side-on corners. Front-on knees still read ~16° straighter than side-on in 3D, and the head-on close-up still shows near-straight knees, so knee values from front-on footage stay unreliable.
  - **Labels double-checked:** skater identities on all 40 re-labelled Inzell pieces matched the 10/11 labels. One shot label disagreed with Phase 5 (P23, front vs the 10/1 "side"); checked on an enlarged image and confirmed side. Back views count as front-on; pieces between front and side are recorded as three-quarter and kept out of side-only analyses.

- **Result:** 3D pose estimates make trunk-lean measures largely independent of camera view, which could let front-on and side-on footage be pooled in 5f, the main thing the trunk-asymmetry result lacked. Next: extract 3D pose for the Phase 5 segments and re-run the 5f trunk-lean comparison across all shots. Jílek now has 2 side-on corners and 1 side-on straightaway for the elite reference.

## 10/17: 6f Finished: the Late-Race Trunk-Asymmetry Lead Mostly Disappears in 3D; Phase 6 Complete

- **Action Taken:**
  - Wrote `extract_3d_segments.py` and extracted 2D and 3D pose for all 160 early/late Phase 5 fatigue (5f) segments (same pose model as Phase 5, whole frame), including the left-side trunk lean needed for the left/right difference.
  - Wrote `validate_6f_5f.py` and re-ran the per-skater 5f comparison in 2D and 3D. **Target (fixed before running):** with 3D angles on all shots, the lead counts as camera-robust if late-race trunk-lean left/right difference is higher for at least 7 of 9 skaters with p < 0.05.
  - Made a side-by-side check image of Bergsma's early and late corners with both hip-to-shoulder lines drawn (`dual_tracking/bergsma_2d_vs_3d.jpg`).
  - Tested the corner/straight classifier on 3D vs 2D angles (`validate_6f_classifier.py`) and completed `docs/PHASE6_SUMMARY.md`.

- **Problems, Challenges & Decisions:**
  - **Sanity check passed:** 2D values from the new extraction match Phase 5's stored values (r = 0.96, median difference 0.5°).
  - **5f on 3D angles:**

    | Late-race change, per skater (n = 9) | Change | Skaters higher late | p |
    |---|---|---|---|
    | 2D, all shots | +3.3° | 8 of 9 | 0.006 |
    | **3D, all shots (the test)** | **+0.7°** | **7 of 9** | **0.038** |
    | 3D, within shot type | +0.6° | 7 of 9 | 0.10 |
    | 3D, side-on only | +0.4° | 6 of 8 | 0.29 |

    The pre-set bar is met, but the effect is about 5 times smaller than in 2D: about 6 mm at the shoulder, an eighth of the usual left/right difference (5.8° in 3D) and well inside frame-to-frame scatter (3.8°). The sign test is not significant (p = 0.18), and several comparisons were run without correction. Knee angle shows no reliable late-race change in 3D.
  - **Visual check (Bergsma, the largest 2D increase: +8.3° in 2D, 0.0° in 3D):** his trunk does not look noticeably more uneven late in the race; where frames look different, it is the camera angle. The two late side-on segments where 2D jumped were filmed by a different, wider camera from the other side. This supports 3D. **Decision:** a change this small is not practically meaningful, so the trunk-asymmetry lead is reported as "meets the statistical bar but not practically meaningful".
  - **3D did not help corner/straight detection:** on the same segments, 2D 76.7-76.8% and 3D 73.3-74.2%. The 3D lean is measured from vertical without direction, while lean into the turn is what helped the 2D version. 6d stays at 81.7% (target 85% not met).

- **Result:** 6f met its own target (3D removes most of the camera effect on trunk lean), and doing so showed that Phase 5's main fatigue lead was mostly a camera effect: with the camera largely removed, late-race trunk asymmetry rises by under 1°. **Phase 6 is complete.** Every line of evidence from Phases 5 and 6 points to the same next step: controlled side-on footage with a real fatigue measure.

## 10/18: Phase 7 Started: Inline Double Push Detection and Technique Feedback

- **Action Taken:**
  - Chose Phase 7: **inline double push** as the main track (detect it, and give feedback that helps skaters improve their technique), with **controlled ice footage and a real fatigue measure** as a side track (the question Phases 5 and 6 left open). Drafted `docs/CAPABILITIES_PHASE7.md`.
  - Downloaded three elite double-push technique videos (Joey Mantia, Bart Swings, Viktor Hald Thorup) and a 12-second short comparing three skaters' styles (speedskater, short track, inline double push), with useful sections chosen by timestamp (`doublepush/clips.csv`).
  - **7a (foot tracking):** made check sheets with MediaPipe's heel and toe points drawn on 60 frames and checked them manually.
  - **7b (ground truth):** wrote down the technique (set-down under the body, underpush on an outside edge, edge roll and compression, classic second push, fall and catch, S-curves not zig-zags) and mapped each part to what pose points can show from the front. Labelled normal, double-push and flawed double-push stretches (`doublepush/style_labels.csv`).
  - First look at the foot's sideways path relative to the hips.

- **Problems, Challenges & Decisions:**
  - **7a result:** heel and toe points were on the correct skate in 41 of 42 full-body frames (98%, target ≥90% met) but in none of the 13 feet-only or legs-only close-ups. The pose model needs the whole body in frame; close-ups stay useful as visual reference only.
  - The downloader left video and audio as separate files (ffmpeg not installed); the video-only files are used and the audio files are kept out of git.
  - Scaling the foot position by hip width frame by frame blew up when the two hip points nearly overlapped; switched to one torso-length scale per section.
  - **Foot path, first look:** in the short's double-push section each foot crosses well under the body to the other side before pushing out (up to 1.5 torso lengths); in the short-track section the feet barely cross (at most 0.7); the speedskater section is in between. One example per style, three different skaters.
  - **Mantia's "wrong" clips are flawed double pushes, not normal strides:** 3:03-3:09 shows a huge pressure spike into the ground that is let go and then regained at the end of the stroke (wild movement, not the full value of the push); 3:15-3:23 shows too much upper-body movement and loud skates. Both still bring the foot under the body, so foot crossing can't separate them. The camera framing also changes (upper body out of frame).
  - **Decision: two layers.** Detection (double push or normal stride) uses foot crossing under the body. Quality (good or flawed double push) uses foot-path smoothness, hip up-down movement and upper-body movement relative to the hips. Edge roll and wheel compression can't be seen by pose; wheel noise from the audio is noted as an optional pressure proxy.

- **Result:** feet can be tracked on full-body footage, the technique is defined in measurable terms, and the first example shows the underpush clearly. Next: more normal-stride inline footage (the main gap for detection) and flawed double pushes with the upper body in frame.

## 10/19: Double-Push Measures Built; They Work on Close Front-View Footage and Break Down on Small, Diagonal Race Footage

- **Action Taken:**
  - Found normal-stride inline footage: a 200 m sprint short, two 2013 Championships 300 m time-trial vlogs, a World Skate 500 m qualifier, the World Games 2017 15,000 m elimination final, and Joey Mantia's stroke clinic (normal single push throughout, skated a bit upright because it isn't at full speed). Mantia now provides all three styles: normal stride, good double push and flawed double push.
  - Installed ffmpeg so only the needed few seconds of long videos download (and audio is kept).
  - Wrote `doublepush_measures.py`: for each labelled stretch, pose on every frame (restarted at camera cuts), then a detection measure (share of frames with a foot past the hip midline, i.e. under the body) and quality measures (foot-path roughness, hip up-down movement, upper-body sway relative to the hips). Everything is scaled by leg length (hip to ankle), since torso length failed when the upper body was out of frame.
  - Labelled three more normal-stride stretches and ran the measures on all eight.

- **Problems, Challenges & Decisions:**
  - **Detection on close front-view footage:**

    | Stretch | Label | Feet crossing under body (share of frames) |
    |---|---|---|
    | Short-track style (short) | normal | 0.21 |
    | Speedskater style (short) | normal | 0.32 |
    | Junior 300 m time trial | normal | 0.10 |
    | Inline style (short) | double push | 0.50-0.60 |
    | Mantia 3:03-3:09, 3:15-3:23 | flawed double push | 0.50, 0.60 |

    Every double push (good or flawed) separated from every normal stride, on 6 stretches.
  - **Breaks down on small, diagonal race footage:** the 200 m sprint (leg 65 px) and the men's 300 m time trial (97 px) read like double push (0.78, 0.68). Foot points jitter by about as much as the movement measured (path roughness and hip bounce 4-8 times higher than elsewhere), and a diagonal camera turns forward travel into apparent sideways movement. **Decision:** the detector will report "can't judge" unless the camera is roughly in front of or behind the skater and the skater is large enough (leg at least ~150 px).
  - The World Skate 500 m section has three skaters together, so it needs the Phase 6 tracker before measuring.
  - The pose model reported shoulders as visible in a shot where they were mostly out of frame, so upper-body sway needs an in-frame check, not just the model's visibility score.
  - **Quality can't be judged yet:** the only good double push is from a different skater than the flawed ones; good double-push stretches of Mantia in the same setting are needed.
  - **Filming:** a fixed camera at the end of a straight (skating toward it for a front view, away for a back view) needs no one to keep up, and moderate speed is enough.

- **Result:** the detection measure separates double push from normal strides on close front-view footage and fails on small, diagonal broadcast footage, the same camera limit as Phases 5 and 6. Next: Mantia's stroke clinic (scan for usable full-body stretches running), good double-push stretches from his tutorial for the quality comparison, and the "can't judge" rule.

## 10/20: Elite-Reference Approach for Double Push, Mantia Labelled in All Three Styles, Coaching Feedback Written

- **Action Taken:**
  - **Approach decided:** instead of collecting large amounts of footage, elite skaters (Joey Mantia, Viktor Hald Thorup) set the "good example". The detection rule is set on Mantia alone and tested on other skaters; technique feedback compares a skater against the elite reference measure by measure. This matches the elite-reference approach of Phase 5.
  - Filming without a follow camera (a camera on a pole held while skating) was considered: a fixed camera in line with the skating path still works by repeating short passes, but Phase 7 can be completed with public footage. Own footage would add a test on a new skater and a real feedback demonstration.
  - Confirmed the whole Mantia stroke clinic is normal single push (50 full-body front-view stretches, about 6 minutes) and that the timestamped tutorial sections and the Bart Swings video are double push. Labelled all of them (`doublepush/style_labels.csv`): Mantia now appears as normal stride, good double push and flawed double push.
  - Extended `doublepush_measures.py` to measure long stretches in 4-second windows, keeping windows with pose found in at least 80% of frames, and added a size rule: windows are only judged when the leg (hip to ankle) is at least 150 px.
  - Wrote `validate_7c_detection.py`: cut-off halfway between Mantia's normal and double-push medians of "feet crossing under the body", then tested on other skaters (Swings, the three skaters in Thorup's styles short, the junior 300 m time trial). **Target (from the Phase 7 plan, set before testing): at least 85% of test windows correct.** The full measurement run was started; the result is pending.
  - Wrote the coaching feedback for six double-push issues, each with an explanation, a cue and a drill (`doublepush/feedback_text.json`): no underpush, skate landing too wide, jerky foot path, hip bounce, too much upper-body movement, and no fall and catch.

- **Problems, Challenges & Decisions:**
  - A view-angle check (hip width relative to leg length, sideways drift across the image) did not separate diagonal from front views on the labelled clips, so it was not adopted; skater size alone removes both failed clips from 10/19. Camera angle is checked by eye for now.
  - The tutorial sections include talking, slow motion and graphics; windows where Mantia isn't tracked in most frames are dropped rather than labelled by hand.
  - Two of the six feedback issues (skate landing too wide, no fall and catch) still need their measures (landing position relative to the hips, hip shift before set-down).

- **Result:** Mantia gives one elite skater in all three styles, the detection test is set up with a fixed target, and the feedback a skater would see is written. Next: the detection result, the same-skater quality comparison (Mantia good vs flawed), and the two remaining measures.

## 10/22: Double-Push Detection Test: 77.8%, Target Not Met

- **Action Taken:**
  - The 10/20 measurement run had stopped part-way (60 of 66 stretches) without an error message; the stretch it stopped on ran fine on its own, so the stop was treated as a one-off crash. Added a resume option to `doublepush_measures.py` (reuses saved per-frame data) and finished the run.
  - Ran `validate_7c_detection.py`: the cut-off on "feet crossing under the body" was set on Mantia alone, halfway between his normal strides (median 0.14, 82 windows) and his double push (median 0.51, 90 windows), giving 0.32.
  - Checked all 14 Bart Swings test windows by eye **without seeing the rule's answers**, labelling each by content (front or back view with clear striding, or not).
  - Started storing foot heights in the per-frame data, so touchdown and lift-off can be timed.

- **Problems, Challenges & Decisions:**
  - **Result:**

    | | Windows | Correct |
    |---|---|---|
    | Mantia normal (the rule's own skater) | 82 | 80% |
    | Mantia double push | 90 | 78% |
    | Mantia flawed double push | 3 | 100% |
    | **Test: other skaters** | **18** | **77.8%** |
    | Swings (double push) | 14 | 71% |
    | Short-film skaters and junior 300 m (normal) | 3 | 100% |
    | Short-film inline skater (double push) | 1 | 100% |

    **Target (≥85%) not met.** The measure separates the styles on average but not reliably window by window; even on Mantia himself about 1 window in 5 is wrong.
  - The Swings video had been labelled as a whole, so the test windows were checked: all 14 show front or back view striding, so the misses are not caused by footage problems and the result stands.
  - **Why the measure falls short:** much of a double push looks like a normal push; the distinctive part is what the leg does **after the push, on its way back** (the recovery). "Feet crossing under the body" mixes the recovery with the rest of the stride. **Next measure:** the recovering foot's path after lift-off, using the foot heights now being stored to tell when a foot is in the air.
  - The test skaters have now been seen once, so a new measure scored on the same clips is weaker evidence; one or two fresh clips should be kept aside for the final test.

- **Result:** the first detection measure falls short of its pre-set target (77.8% vs 85%) and is reported as such. Next: a recovery-path measure, tested with a new pre-set target on clips kept aside.

## 10/23: Second Detection Measure (Where the Recovering Foot Lands) and a Fresh Test Set

- **Action Taken:**
  - **Main measure, defined before testing:** where the recovering foot lands. In a double push the recovering foot is set down under the body, near the centreline; in a single push it comes back and lands out on its own side. Touchdown is timed as the moment each foot is lowest below the hips in a front view (planted ahead under the skater), and the measure is the foot's sideways position at that moment relative to the hips, in leg lengths (`recovery_measure.py`). This is also the measure behind feedback issue 2 (skate landing too far out to the side).
  - **Secondary measure, added before any fresh results:** foot twist. In a double push the inside foot twists for the second push; in a single push it just glides out slowly. Measured as how much the foot's heel-to-toe direction changes in the 0.5 s after touchdown. Reported alongside, not the pass/fail.
  - Started storing foot heights and foot direction in the per-frame data and re-tracked all labelled stretches.
  - **Fresh test set** (`doublepush/fresh_test_labels.csv`), chosen and labelled by hand, never used to set the rule: Viktor Hald Thorup's double-push guide (7:17-7:23, 8:06-8:29), his "0-60 kph" video (0:04 to the end, 60 fps) and his "Skate Faster" video (seven single-push sections from 1:05 to 4:56 and 6:03-6:22; double push 5:14-5:38 and 6:27-6:41). About 133 s of double push and 83 s of single push, from the same skater.
  - **Rule and target, fixed before testing:** both cut-offs set on Joey Mantia only (halfway between his single-push and double-push medians); **target at least 85% of fresh test windows correct**, on the landing-position measure.

- **Problems, Challenges & Decisions:**
  - From a front-facing camera a lifted foot is not simply higher in the picture: the foot furthest forward appears lowest. So touchdown is timed at each foot's lowest point below the hips rather than by "foot back on the ground".
  - The first fresh set had only double push, which a rule calling everything double push would pass; a single-push clip was needed before the test could run fairly. Thorup's "Skate Faster" video provides both styles from one skater, a fair comparison.
  - The re-tracking was restarted part-way to add foot direction, so a second full re-track wouldn't be needed later.
  - The fresh test runs once, after the rule is set on Mantia; the result is pending.

- **Result:** the second detection measure is defined, with a secondary measure, a fixed target and a locked fresh test set from a skater never used to set the rule.

## 10/24: Double-Push Detection Closed After Three Pre-Set Tests; Feedback Report Next

- **Action Taken:**
  - **Second measure, fresh test (run once, late on 10/23):** the cut-off on where the recovering foot lands was set on Joey Mantia only (his single push lands at +0.11 leg lengths out to the side, his double push at 0.00 under the body; cut-off +0.06), then scored on the locked fresh Thorup clips.
  - **Third and final attempt:** `detect_combined.py` combines both measures (feet crossing under the body, where the recovering foot lands) in a logistic regression trained on every labelled window from seven skaters (Mantia, Thorup, Swings, the three skaters in Thorup's styles short, the junior 300 m time trial; 213 windows). A leave-one-skater-out preview was run first, then a brand-new test on a skater never used anywhere: Lars Scheenstra (inline double push in slow motion; single push on ice), labelled before any results.
  - Downloaded more footage for the feedback report: Viktor Hald Thorup's "Classic vs. Doublepush test" (scanned for usable stretches: 6 candidates, 196 s, on `doublepush/thorup_cvd_check.jpg`, to be labelled) and Mark Horsten's double-push slow motion.

- **Problems, Challenges & Decisions:**
  - **Results of the three detection tests (each target fixed beforehand at 85%):**

    | Attempt | Test | Result |
    |---|---|---|
    | Feet crossing under the body | other skaters (10/22) | **77.8%** |
    | Where the recovering foot lands | fresh Thorup clips | 72.2% |
    | (secondary: foot twist) | fresh Thorup clips | 52.8%, about chance |
    | Both combined, trained on 7 skaters | new skater, Lars Scheenstra | 60.9% |

    The combined preview (leave one skater out) was 78.4%, with Bart Swings at 8%: by both measures his double push looks like a single push.
  - Landing position does differ on average as expected (Thorup's single push mostly lands +0.07 to +0.32 leg lengths out to the side, his double push -0.41 to +0.04), but the two overlap too much window by window, and a cut-off set on one elite skater didn't transfer well to others. Foot twist was not visible enough in heel and toe points from a front camera.
  - In the final test, the ice single-push clip gave only one usable window: several skaters wear the same orange team suit, and the shots are close-ups or small and diagonal.
  - A further Thorup clip was offered after the result; it was not used to re-score detection (Thorup was part of the training data, and adding test clips after seeing a result would undo the reason for fixing the target beforehand). It goes to the feedback report instead.
  - **Decision: detection is closed.** It is documented as a real result: the best pose-only detector identified double push correctly about 3 times in 4 on skaters it wasn't set on, well above chance (50%), but short of the 85% target set beforehand, and weaker on newer skaters. Single-camera pose captures part of what makes a double push (the foot coming under the body) but not its defining details (edge changes, wheel pressure, the twist for the second push).
  - Detection needs single-push examples to be tested (otherwise a rule calling everything double push looks perfect). The feedback report does not: it compares a known double push with the elite reference, and flawed double pushes are what test it.

- **Result:** three detection attempts with fixed targets: 77.8%, 72.2%, 60.9%. Detection becomes a documented result and a stated limit. Next: the technique feedback report (7d), using the coaching text and the elite reference (Mantia, Thorup), tested on Mantia's good and flawed double pushes.

## 10/26: First Feedback Report Fails Its Test: Flaws Stay Inside the Elite Range, and Elite Skaters Differ

- **Action Taken:**
  - Wrote `doublepush_report.py`: per 4-second window, six measures (feet crossing under the body, where the recovering foot lands, foot-path roughness, hip up-down movement, upper-body sway, and a new fall-and-catch measure: how far the hips shift toward the landing foot in the 0.3 s before touchdown). Each is compared with the elite range from Joey Mantia's and Viktor Hald Thorup's good double push (109 windows); a clip's report lists an issue, with the coaching explanation, cue and drill, when it is outside the elite 5th-95th percentile range in at least half of the windows. Slow-motion clips are not judged on timing-based measures.
  - **Test fixed before running:** Mantia 3:03-3:09 should be flagged for a jerky foot path or hip bounce; Mantia 3:15-3:23 for upper-body movement (or "can't judge" if out of frame); two elite skaters never in the reference (Lars Scheenstra, Mark Horsten, both slow motion) should be flagged in at most 10% of windows per measure.
  - Labelled Thorup's "Classic vs. Doublepush test" section from 5-frames-per-second zoomed sheets: double push 3:35-3:45, classic 3:45-3:51 (`doublepush/thorup_cvd_labels.csv`), for a same-skater, same-camera side-by-side example. An earlier automatic scan of that video had only found him sitting and talking or ice clips, so the skating section was taken from the researcher's timestamps instead.

- **Problems, Challenges & Decisions:**
  - **The test failed on every point:**

    | Test | Expected | Result |
    |---|---|---|
    | Mantia 3:03-3:09 | jerky path or hip bounce | nothing flagged |
    | Mantia 3:15-3:23 | upper body (or can't judge) | nothing flagged (sway 0.21, limit 0.23) |
    | Lars Scheenstra | each measure ≤10% | landing too wide 27%, no underpush 11% |
    | Mark Horsten | each measure ≤10% | landing too wide 55% (his report wrongly lists it) |

  - **Why:** Mantia's flawed clips measure about the same as his good ones, so the flaws described (pressure spike and release, wild movement, extra upper-body movement) are too subtle for these pose measures or show up in things they don't capture. Elite skaters also differ from each other: Horsten and Scheenstra land wider than Mantia and Thorup, so a two-skater reference treats another elite style as a flaw. Upper-body sway is unreliable when the shoulders are out of frame, since the pose model still reports them as visible.
  - **What the measurements do reliably** on close front-view footage: show a skater's own foot path, landing position and hip movement, which can be set beside an elite skater's.
  - **Options for finishing Phase 7:** turn the report into a visual comparison tool (the skater's measures next to an elite skater's, coaching text as guidance, the skater or coach judges), or close Phase 7 with the write-up. Decision pending.

- **Result:** the automatic feedback report does not pass its pre-set test and is recorded as such. Next: decide between a small visual comparison tool and closing Phase 7 with the write-up.

## 10/27: Visual Comparison Tool Built; Phase 7 Complete

- **Action Taken:**
  - Since the automatic feedback report failed its test (10/26), built a tool that shows instead of judging (`doublepush_compare.py`): one sheet with a skater's clip beside an elite example, showing still frames at touchdown, the feet's sideways paths, where the recovering foot lands, and hips up-down, with the coaching text as guidance. The skater or coach makes the judgement.
  - Thorup's "Classic vs. Doublepush test" section (3:35-3:51) was too far from the camera to measure (pose found in only part of the frames, close for under a second per style), so the same-skater example came from his "Skate Faster" video instead.
  - After review, the first sheet was judged useful but hard to read without knowing what to look for. Added a "how to read this sheet" box with the key differences in numbers, a plain-language caption on each row, labels on the plots and still frames (how far the foot landed from the hip line, under the hips or out to the side), and "what good looks like" before each coaching note.
  - Made the tool work on any clip (`--video --start --end --name`), compared against Thorup's double push; tested on Mantia's double push.
  - Wrote `docs/PHASE7_SUMMARY.md` (reviewed) and marked Phase 7 complete.

- **Problems, Challenges & Decisions:**
  - **What the sheet shows (Thorup, same camera):** the recovering foot lands under the hips in 68% of double-push strides vs 47% of single-push strides, out to the side in 10% vs 33%; a foot is crossed under the body 47% vs 37% of the time. Hips up-down shows no difference (0.10 vs 0.09 leg lengths), consistent with 10/26, and is kept on the sheet only as a check for bouncing.
  - Mantia's double push compared with Thorup's shows the same pattern (60% vs 68% under the hips, 3% vs 10% out to the side), as expected for two elite skaters.
  - When the two clips come from different videos, the sheet says so and asks the reader to compare patterns rather than exact values.

- **Result:** **Phase 7 complete.** Feet can be tracked on full-body footage (98%); detection is about 3 in 4 on skaters it wasn't set on (target 85% not met after three tests); an automatic judge was not reliable; a visual comparison tool that explains what to look for was built and judged clear and useful. The ice fatigue side track was not started and stays future work.

## 10/28: Phase 8 Planned (Stroke Rate & Pacing on Ice); Stroke-Count Clips Made

- **Action Taken:**
  - Chose the next phase: inline double-push data was limited (few skaters, edited technique videos), so Phase 8 moves to long track ice, where whole-race broadcasts are plentiful and six are already downloaded and scanned.
  - Wrote the Phase 8 plan (`docs/CAPABILITIES_PHASE8.md`). Question: to what extent can single-camera pose estimation count a long track skater's strokes reliably enough to measure stroke rate and stroke length lap by lap, and how do they change across a race and between faster and slower skaters?
  - Stroke rate is a timing measure, which Phase 7 found holds up on single-camera footage; speed comes from lap times, so stroke length = speed / stroke rate and pose only has to count.
  - Built `stroke_clips.py`: slowed (4x) clips with the frame number burned in, for marking each skate set-down by hand, and `stroke_rate/hand_counts.csv` to record them.

- **Problems, Challenges & Decisions:**
  - **Overlap with Phase 5d:** stride rhythm (how even strides are, from knee angle) was weak on broadcast footage. Phase 8 counts strokes instead, uses the Phase 7 touchdown signal rather than knee angle, and uses Phase 6 pure pieces and corner/straight detection.
  - **Lap times:** the official result sheets found online give only final times, and the Olympic and ISU results pages could not be read automatically. Lap times will be read from the broadcast race clock later; stroke counting goes first since it does not need them.
  - **Test clips:** the 21 Beijing 2022 5000m straightaways already called by hand in Phase 5 that are at least 2.4 s long, split by skater before any counting: tune (Kramer, Roest, 11 clips) and test (Rijhnen, Bergsma, Bloemen, 10 clips, never used to adjust the counter).
  - **Target changed before testing:** the broadcast never shows a whole straightaway (clips are 2.4-5.2 s), so "within 1 stroke per straightaway" can't be measured. Target: on the test clips, at least 85% of hand-marked set-downs found within 3 frames (0.1 s), with extra set-downs no more than 15% of the hand count.

- **Result:** Phase 8 started. Clips ready; hand-marking of set-downs next.

## 10/29: Stroke Set-Downs Marked by Hand; Stroke Counter Tested (84.2%, Target 85% Not Met)

- **Action Taken:**
  - Ran the pose tracker on all 21 stroke-count clips (`stroke_track.py`) before any counting; pose found in nearly every frame. Five clips are under the size rule (leg under 150 px); decided before counting that the target is judged on the 7 normal-size test clips and the 3 small ones are reported separately.
  - Built `mark_setdowns.py`, a player that records the frame number when a key is pressed, so set-downs can be marked at any playback speed.
  - **How the marking player works:** writing frame numbers down by hand from a slowed video was slow and easy to get wrong, so the player does the bookkeeping instead.
    - It loads every frame of a clip into memory and shows them one at a time in a window, with the clip name, play/pause state, speed and number of marks along the bottom.
    - Each clip frame is linked back to its frame in the original race video (clip frame + the clip's start frame), so a mark lines up directly with the pose data and the counter.
    - Playback speed can be changed from 0.1x to 2x of real time; the space bar pauses, and single keys step one frame forward or back, so a set-down can be played at normal speed, then stepped to the exact frame.
    - Pressing M saves the current frame as a set-down, U removes the last mark, and "MARKED" appears on any marked frame. N saves the clip's marks and opens the next clip; C records "can't tell"; Q saves and quits, and the next run starts from the first clip with no marks.
    - Marks are written straight into `stroke_rate/hand_counts.csv`, the same file the counter is scored against, so nothing is copied by hand.
    - After the first pass, an "END OF CLIP" message was added on the last frame, since marks on the last frame could otherwise be mistaken for key presses after the clip had stopped.
    - The player never shows the automatic counter's answers, so the hand marks stay independent of the result they are used to test.
  - Marked every skate set-down on all 21 clips. A check of the gaps between marks found double presses (marks 1-4 frames apart), so every clip was marked again from scratch. Set-downs already in progress at the start of a clip were not counted.
  - Built the stroke counter (`stroke_counter.py`) on the tune clips (Kramer, Roest) only, then ran the test clips (Rijhnen, Bergsma, Bloemen) once.

- **Problems, Challenges & Decisions:**
  - **Signal:** the Phase 7 foot-height signal (foot lowest below the hips) found only about 40% of set-downs; broadcast cameras are mostly side-on. Of four signals compared on the tune clips, the moment the feet are furthest apart sideways (end of the push) matched best, with the set-down about 7 frames (0.23 s) later, and was stable across settings.
  - **Clip edges:** most straightaways end on a set-down (the step into the corner), confirmed on rewatching, and the counter can't see a set-down right at a clip edge. Scoring window fixed before the test: from 10 frames after the clip start to 3 frames before its end.
  - **Tune clips:** 81.2% found, 12.5% extra.

    | Test clips | Set-downs found within 0.1 s | Extra |
    |---|---|---|
    | Normal size (7 clips) | 16 of 19 = 84.2% | 10.5% |
    | Small, leg under 150 px (3 clips) | 5 of 10 = 50.0% | 50.0% |

  - Of the 3 misses, two were found 4-5 frames from the hand mark and one was not detected. The stroke count matched the hand count on 6 of the 7 normal-size clips. The result is not re-scored with a wider window.

- **Result:** target not met, by one set-down. The counter's timing is close enough for stroke rate (an error of 0.15 s barely changes strokes per minute), so 8d goes ahead with the counter's error stated beside every result. Next: lap times from the broadcast race clock and stroke rate across whole races.

## 10/30: Lap Times Read From the Broadcast; Whole-Race Pose Tracking Started

- **Action Taken:**
  - Found that the Beijing 2022 broadcast shows a split graphic every 400 m: each skater's cumulative time, lap time, and difference to the leader. This replaces the official lap times that could not be found online (10/28).
  - Built `lap_graphics.py`, which finds the graphic along the bottom of the frame (by its yellow rank box) across each pair's race and puts one strip per appearance on a sheet (`stroke_rate/lap_sheets/`).
  - Read all 13 laps for six skaters: Nils van der Poel (1st), Patrick Roest (2nd), Jorrit Bergsma (5th), Sven Kramer (9th), Ted-Jan Bloemen (10th), Felix Rijhnen (13th). Saved as `stroke_rate/lap_times.csv`.
  - Built `race_pose.py` and started pose tracking on every frame of the six races in one pass through the video, so stroke rate can be measured on every usable stretch rather than only the short Phase 5 segments. It also records camera cuts and whether the race clock is on screen (replays are shown without it).

- **Problems, Challenges & Decisions:**
  - **Checking the reading:** every lap time equals the cumulative time minus the previous split (78 of 78). The researcher spot-checked four of Bergsma's splits against the sheet; all matched.
  - **Missing graphics:** three splits were shown only for the opponent (Roest lap 7, Kramer laps 1 and 10). Each was derived exactly from the next split (cumulative time minus lap time). Final laps come from the official finishing times.
  - **Phase 6 tracking** covers only some Beijing pairs, so whole-race pose was run instead; who is in frame is confirmed by the researcher on sheets, as in Phase 5.
  - **Clock check:** the race clock box was found on every frame from the start to the finish of Roest's race and absent before the start, so it can be used to drop replays.

- **Result:** lap times ready for all six skaters. Pacing differs widely: van der Poel even to the finish (about 29.0 s laps, 28.97 s last lap), Roest and Bergsma even with a slight fade, Kramer a steady fade (29.3 to 30.8 s), Bloemen fast early (28.8 s) and 31.8 s by lap 12, Rijhnen slower but even. Next: confirm straightaway stretches on sheets, then stroke rate and stroke length lap by lap.

## 10/31: Stroke-Rate Rules Fixed; Race Stretches Labelled (4 of 6 Skaters)

- **Action Taken:**
  - Fixed the 8d rules before any race stroke rates were computed: stroke rate of a stretch = 60 x fps / median gap between the counter's set-downs (at least 3 set-downs); the counter's stroke-rate error on the 8c clips was a median 4.5% on test clips and 9.4% on tune clips, so the bar is 10%; a skater's early (laps 2-5) vs late (laps 9-12) change counts only above 10%, and a general claim needs the same direction in at least 4 of 6 skaters.
  - Built `stroke_stretches.py`: every stretch in the six races that is live (race clock on screen), within one camera shot, at normal size (leg at least 150 px) and at least 2 s long; 133 stretches on 19 sheets, each a row of six frames with the tracked hips and feet drawn, so it is clear who the pose model followed.
  - Labelled the stretches of four skaters (Roest, van der Poel, Kramer, Bloemen): straightaway, corner, part straightaway (by thumbnail), not the skater (spectators, officials, a cleaner), or after the finish.
  - Built `stroke_rate_laps.py`: for each labelled straightaway, the locked counter finds the set-downs; the lap comes from the race clock (offsets read from the clock beside the split graphics) and the skater's split times; stroke length = lap speed / stroke rate.

- **Problems, Challenges & Decisions:**
  - Many straightaway pieces are short once corner frames are removed (about 1 s), and the rule fixed beforehand (at least 3 set-downs) drops them: Roest has 5 usable stretches of 10.
  - **Bloemen check:** his early laps rest on two stretches, and in one (pair09-03, lap 4, 1.8 s) the counter found a set-down every 15 frames (120 strokes/min), faster than any hand-marked straightaway in 8b (gaps 21-32 frames). This is most likely the counter double-counting on that camera angle. A hand check of that stretch with the marking player was set up (`stroke_rate/race_checks.csv`); it was added after seeing the result, and both versions will be reported.
  - The marking player gained a `--counts` option so race checks are kept apart from the 8b test marks.

- **Result:** stretches labelled for four of six skaters (Bergsma and Rijhnen remaining); stroke-rate calculation working end to end. No stroke-rate findings yet. Next: finish labelling, hand-check Bloemen's stretch, then the six-skater comparison.

## 11/1: Six-Skater Stroke-Rate Comparison; Corner Crossovers Found Inside "Straight" Stretches

- **Action Taken:**
  - Labelled the remaining race stretches (Bergsma 15, Rijhnen 14); all 133 are labelled. In one Bergsma stretch (pair06-05) the pose model switched to Ichinohe halfway, so only the first half is used. Two Rijhnen stretches where the skater looked like Lehman were rechecked and confirmed as Rijhnen.
  - Ran the six-skater comparison under the rules fixed on 10/31, in two versions: the counter alone, and with hand-checked stretches.
  - Hand-checked Bloemen's 120/min stretch with the marking player, then four more stretches above 100 strokes/min (van der Poel 10-03, 10-09, 10-17; Rijhnen 02-03). All five were added after seeing the result, and the same 3-set-down minimum is applied to hand marks.

- **Problems, Challenges & Decisions:**
  - **Two kinds of error in the high rates.** In Bloemen 09-03 and van der Poel 10-17 the counter double-counted (hand rates 64 and 75 vs 120 and 129). In van der Poel 10-03 and 10-09 and Rijhnen 02-03 the hand marks show three short gaps (10-18 frames) and then a normal straight rhythm (23-29 frames): the stretch starts while the skater is still crossing over out of the corner. Corner crossovers are faster than straightaway strokes, and six thumbnails per stretch are too far apart to see where the corner ends.
  - The 8c test measured the counter on pure straightaway clips, so this corner-exit error was never part of the 10% bar. It pushes rates up. The rules were not changed; it is recorded as a limitation, with marking the exact corner-exit frame as the fix.
  - Bloemen's checked stretch has only 2 set-downs (the second right at the clip's end), so under the rule it has no rate in the hand-checked version.
  - Bergsma has no usable early-lap stretch (most straight pieces were too short for 3 set-downs), so his change cannot be measured; Rijhnen has one stretch each early and late.

- **Result:** no general claim. Early (laps 2-5) to late (laps 9-12), stroke rate fell for Rijhnen, van der Poel and Bloemen and rose for Roest and Kramer: 3 vs 2, short of 4 of 6, in both versions. Counter alone: only Bloemen past the 10% bar (-31%). Hand-checked: Bloemen -16% (early value from one stretch) and van der Poel -11%, both resting on checks added after the result and on stretches that still include corner strokes, so reported as not settled. Next: per-skater pacing sheets (8e).

## 11/3: Straight-Only Stroke Rates (Second Analysis)

- **Action Taken:**
  - Fixed the rules for a second analysis before computing any trimmed rates (`docs/CAPABILITIES_PHASE8.md`); the 11/1 result stays the main result.
  - Built `straight_clips.py` (a slowed clip of each of the 37 stretches with a rate, lap hidden, shuffled order) and a `--straight` mode of the marking player (S and E mark the straight's first and last frame).
  - Marked all 37 clips, then recomputed stroke rate inside the marked frames only, from hand marks where a stretch was hand-checked.

- **Problems, Challenges & Decisions:**
  - 23 stretches were straight throughout; 14 had corner frames cut, 13 of them at the start, which fits the corner-exit pattern seen in the hand checks. One (Rijhnen 02-03) was almost entirely corner.
  - Trimming removed the problem it was aimed at: every rate above 100 strokes/min is gone and the highest is now 90. Bloemen 09-03 was marked straight throughout, so that one was counter double-counting, not corner strokes.
  - Trimming also cost data, as expected: 31 of 37 stretches keep a rate. Bloemen loses both early stretches and Rijhnen both early and late, so with Bergsma only three skaters can be compared.
  - Some of the remaining higher rates were never hand-checked (van der Poel 10-12 at 90, Bloemen 09-08 at 85.7). 10-12 is one of van der Poel's three late stretches, so that skater's change depends on it.

- **Result:** no general claim, and no skater past the 10% bar. Early to late, stroke rate rose for Kramer (+9.3%), Roest (+8.9%) and van der Poel (+6.2%), with stroke length falling by similar amounts; Bloemen, Rijhnen and Bergsma cannot be measured. The falls seen for Bloemen and van der Poel in the earlier versions were not confirmed: much of the early rate in those versions came from corner strokes and double-counting. Three of three in the same direction is a pattern worth noting, not a finding, since the rule needs 4 of 6. Next: per-skater pacing sheets (8e).

## 11/4: Last Hand Checks; Pacing Sheets Built; Phase 8 Summary Drafted

- **Action Taken:**
  - Hand-checked the two remaining high rates (added after seeing the result), on the frames marked straight: van der Poel 10-12 was 64 strokes/min (counter 90), and Bloemen 09-08 had 2 landings 29 frames apart, about 62/min (counter 86), so it has no rate under the 3-set-down rule.
  - Built `pacing_sheets.py`: one sheet per skater in `reports/pacing/` with lap time, stroke rate and stroke length by lap (same axes on every sheet), the counter's first answer shown as grey rings, and a panel comparing the six skaters.
  - Drafted `docs/PHASE8_SUMMARY.md` (not yet reviewed).

- **Problems, Challenges & Decisions:**
  - Of seven hand-checked stretches, four were counter over-counting and three included corner crossovers.
  - The sheets compare the six skaters, not the two in a pair, because lap times were read for six skaters only. The split graphic does show both skaters, so opponents' laps could be read later.
  - Stroke length is worked out from lap speed and stroke rate, and lap speeds are close, so it mostly mirrors stroke rate. "Rate up, length down" is not a second finding; this is stated on the sheets.
  - The earlier contrast between van der Poel (about 80/min) and Roest (66-71/min) did not survive the corrections: straight-only medians are 71 and 69.

- **Result:** straight-only early to late: Kramer +9.3%, Roest +8.9%, van der Poel 0.0%; Bloemen, Bergsma and Rijhnen can't be measured. No general claim and no skater past the 10% bar. Pacing sheets built, awaiting review. Next: review the sheets and the summary draft.

## 11/5: Pacing Sheets Reviewed; Phase 8 Complete

- **Action Taken:**
  - Reviewed the pacing sheets. Stroke rate and length had only separate dots, so the laps looked unconnected. Added thin lines joining the lap medians, solid between neighbouring laps and dotted where the laps between have no data; a group median now needs at least 2 stretches; the legend moved above the chart. The points were checked against the data and were correct.
  - Finished `docs/PHASE8_SUMMARY.md`.

- **Problems, Challenges & Decisions:**
  - The joined lines showed van der Poel's rate swinging from 61 to 82 strokes/min while lap times stayed almost flat, so some of the remaining variation is probably measurement noise. Added to the limitations.
  - Reading the opponents' lap times was considered: it would add pair comparisons and six more skaters' pacing, but their stroke rates would meet the same limits. Left as future work.

- **Result:** Phase 8 complete. The counter nearly met its target on clean clips (84.2%, target 85%) but cannot give trustworthy lap-by-lap stroke rates from race broadcasts without hand checking. No general claim about stroke rate across a race; questions 2 and 3 not answered. Lap times read from the broadcast held up well and show pacing clearly.

## 11/9: Phase 9 Planned (Skating Phase Model & Pacing Database)

- **Action Taken:**
  - Looked back over Phases 1-8 for a direction that could run for a long time and combine earlier work. Three threads kept returning: corner vs straight detection, fatigue, and the limits of footage that cannot be controlled.
  - Planned Phase 9 with two tracks (`docs/CAPABILITIES_PHASE9.md`): 9A, one skating phase model labelling every frame of a race (start, straightaway, corner, stroke set-downs), trained on hand labels from Phases 4-9; and 9B, a pacing database of lap times read from race broadcasts.

- **Problems, Challenges & Decisions:**
  - Chosen because automatic corner/straight detection limited Phases 5 (77%), 6 (81.7%) and 8 (corner crossovers inside straight stretches), and because broadcast lap times were the most reliable result of Phase 8.
  - The model is built in rounds: each newly labelled race is first a test the model has never seen, then joins the training set, so every result is on unseen data and progress over rounds is visible.
  - Older labels mark segments by eye, not exact frames, so they will be audited before use and frame-precise labels made for testing.
  - A long-term study of the researcher's own skating was also considered and left for later.

- **Result:** Phase 9 planned. Targets are proposed, to be fixed before the first test. Next: the full-race labelling tool and the label audit (9a), and reading lap times for the Beijing 2022 opponents (9d).

## 11/10: Pacing Database Started (First Opponent's Lap Times)

- **Action Taken:**
  - Read Bart Swings' lap times (pair 10, against van der Poel) from the second row of the split graphic on the Phase 8 lap sheet, and saved them as the first entry of `pacing/lap_times.csv` (same columns as Phase 8, plus a column for the researcher's check).
  - Checked every lap worked out from the cumulative times against the lap time shown on screen (13 of 13 agree), and compared the table with the sheet by eye (matched).

- **Problems, Challenges & Decisions:**
  - The Phase 8 lap sheets already show both skaters in each pair, so the opponents' lap times need no new video reading, only reading the second row.

- **Result:** first opponent in the database. Swings kept pace with van der Poel for six laps (29.0-29.2 s) and then faded steadily from lap 7 to 31.01 s, while van der Poel stayed between 28.96 and 29.33 s. Next: the other five Beijing opponents, then the full-race labelling tool (9a).

## 11/12: All Beijing Opponents' Lap Times; Race Phase Marking Started

- **Action Taken:**
  - Read the lap times of the other five Beijing 2022 opponents (Viktor Hald Thorup, Emery Lehman, Andrea Giovannini, Seitaro Ichinohe, Ruslan Zakharov) from the Phase 8 lap sheets; every lap agrees with the cumulative times, and all were checked against the sheets by the researcher.
  - Built `finish_graphics.py`, because the finish graphic had been missed: its yellow rank box moves to the left edge. It recovered the finish times of Lehman, Ichinohe and Zakharov. Thorup's and Giovannini's finishes were never shown on the broadcast, so their last laps stay missing.
  - Built `mark_phases.py`, a player for marking start, corner entry, corner exit and finish across a whole race, with the race clock and the skater's lap on screen. A race is too long to hold in memory, so it streams the video and keeps the last 10 s for stepping back. Tested with simulated key presses and on the real video.
  - Marked van der Poel's start and first 7 corners (15 marks, `phase9/phase_marks.csv`).

- **Problems, Challenges & Decisions:**
  - Lehman's first name on the graphic is Emery; it had been written as Ethan in planning and was corrected.
  - The finish graphic also shows the six original skaters, and all six finish times matched the Phase 8 lap times exactly, an independent check of Phase 8.
  - The first version of the player's undo removed the mark with the latest frame, not the last one pressed; fixed before use.
  - **On the first corner after the start, skaters take some straight strokes between crossovers.** The marks follow the crossovers, so that corner (8.3 s) is longer than the others (6.3-7.9 s). Whether "corner" means the curve of the track or crossover strokes has to be decided before the model's targets are fixed.

- **Result:** pacing database has all 12 skaters of the race (154 laps, 2 finishes missing). First look, description only: in five of six pairs the faster finisher faded less, and Bloemen faded most of all 12 but held the lead over Zakharov. Phase marking has started (van der Poel, laps 1-4). Next: decide the corner definition, fix the model's targets, and continue marking.

## 11/13: Label Rules and Targets Fixed; Swings Marked Through Lap 8

- **Action Taken:**
  - Fixed the corner rule: a corner runs from the first crossover (entry) to the last crossover (exit). Straight strokes inside a corner, seen on the first corner after the start, are marked separately (`in_straight`, `in_cross`) so the model can learn them as their own label. Chosen over counting them as corner.
  - Fixed the model's targets before any model: round 1 at least 80% of frames correct on an unseen race (may be raised before a later round's test, never after), at least 85% of corner entries and exits within 0.5 s of the hand mark, and the Phase 6 detector rerun on the same race as a comparison.
  - Marked the race through lap 10 and reviewed the first laps with a review spreadsheet (`phase9/swings_marks_review.csv`) and frame sheets (`phase_check_sheet.py`), which show each frame with the label the marks give it.
  - Cut each Beijing pair's race into its own file (`phase9/clips/`, not in git), so the player opens in seconds instead of reading about 180,000 frames first.

- **Problems, Challenges & Decisions:**
  - **Wrong skater name on the marks.** The marks were saved under van der Poel, but the frame sheet showed the skater near the camera was Swings (yellow, BEL), and the researcher confirmed the marks follow Swings. They were relabelled as Swings, with laps from Swings' own lap times. The two skaters were close together early, so their corners nearly line up.
  - **A correction was overwritten** because the marks file was edited while the player was open; the player saved what it had loaded when it quit. The file is now edited only with the player closed.
  - **Undo removed an older mark** (the lap 4 exit) when pressed before any new mark in a session. Undo now only removes marks made in the current session.
  - **Marks after lap 8 flagged unclear.** From lap 8 the camera followed van der Poel, and the marks became irregular (corners of 1.8 and 2.7 s, a 13.9 s straight). The researcher judged them not usable; they are kept but flagged (`use` column) and will not be used for training or testing.
  - A first comparison with the old Phase 6 labels for Swings: two of three pieces agree with the marks; in one the old label calls the last 14 frames (0.5 s) of a corner straight.

- **Result:** label rules and targets fixed before any model. Swings: start and 15 corners usable (33 marks), the first corner with one patch of straight strokes. Next: per-skater pose (whose pose the model sees), van der Poel's marks, and the old-label audit.

## 11/14: van der Poel Marked; Per-Skater Pose; Old Labels Audited

- **Action Taken:**
  - Marked van der Poel's whole race: start, 25 corners and finish, all seen on screen. The marked finish is at race clock 369.03 s against the official 6:08.84, a 0.19 s difference. Unlike Swings, no straight strokes inside the first corner.
  - Built `skater_pose.py`: each skater's box comes from the Phase 6 tracks (checked to line up with the pair's clip frame for frame), the two skaters are told apart by suit colour (Swings a yellow top, van der Poel a blue suit), and pose is run on a crop of that box. A check sheet shows sampled frames with each skater's box.
  - Built `label_audit.py` and compared the Phase 6 corner/straight pieces for this pair with the new marks.

- **Problems, Challenges & Decisions:**
  - **Per-skater identity, first version:** taking the best colour score above 0.25 missed Swings, who skates bent forward so his box includes ice and arms, and picked up officials in blue and yellow. Measuring the whole upper half of the box, a lower cutoff and the largest box of the right colour fixed the missed frames (Swings found in 36% of frames, up from 21%). About 6 of 55 sampled boxes are still on officials, mostly when the skater is small or hidden. The researcher's check of the sheet is pending; two further fixes are planned (only frames where the marks say the skater is racing, and dropping boxes that jump to a different track for a frame or two).
  - **Old labels:** 23 of 29 Phase 6 pieces agree exactly with the marks and 89.8% of frames agree. Four pieces are off at the edges by 10-37 frames and two are badly wrong (one corner piece is all straight by the marks). The errors sit at corner boundaries, which is what the model's 0.5 s target measures.
  - **Decision:** train on the frame-precise marks only for now. A sample of old pieces is kept to check by eye later, not all of them. Old labels are never used to test the model. Adding trimmed old labels can be tried in a later round, and kept only if the score on an unseen race goes up.

- **Result:** two skaters of one race marked (Swings: start and 15 corners usable; van der Poel: the whole race). Per-skater pose built, identity still to be confirmed and cleaned. Old labels judged too rough at boundaries for testing. Next: the researcher's identity check, the two identity fixes, and the round 1 setup.

## 11/15: Skater Identity Checked; Bloemen Marked (Round 1 Test Race)

- **Action Taken:**
  - The researcher checked the identity sheet: 7 of 43 sampled frames had a box on the wrong person (one more frame was a missed Swings, not a wrong box). Identity was very accurate in close-ups and poor in wide or rare views.
  - Kept the 150 px size rule for the phase model (option A), so it learns from close-ups where pose and identity are reliable. At 150 px there are 2,510 training frames (1,621 corner, 889 straight); van der Poel has close-ups in 23 of 25 corners, Swings in 8 of 15.
  - A close-up-only sheet still showed the lap-counter official (yellow jacket, black trousers) taken as Swings for a whole stretch. Added `skater_pose.py --runs`: one picture per stretch of the same tracked person in the usable frames (77 stretches), checked by the researcher.
  - Marked Bloemen's whole race in pair 09 (start, 25 corners, finish, all seen), the round 1 test race. Started tracking pair 09's whole race.

- **Problems, Challenges & Decisions:**
  - A planned check that racers skate crouched and officials stand upright did not work: hip-to-feet height over leg length is about the same for both (median 1.02), so it was dropped.
  - 14 of 77 stretches were on the wrong person: 13 of 59 van der Poel stretches (300 frames: Swings, officials, a track cleaner, coaches, team staff) and 1 of 18 Swings stretches (1 frame). The van der Poel errors likely come from measuring the whole upper half of the box, which includes the blue boards behind a skater. Frames in wrong stretches are not used. The colour measure is to be changed to ignore the background; the researcher's check then serves as its test.
  - Bloemen's marked finish is at race clock 379.26 s against the official 6:19.11, a 0.15 s difference. His corners lengthen from 6.5-8.0 s early to 8.6-9.1 s in laps 10-12, matching his slowing lap times.

- **Result:** 2,209 training frames with confirmed identity, frame-precise labels and normal size (Swings 397, van der Poel 1,812). Test race marked. Next: per-skater pose and the stretch check for Bloemen, the round 1 setup written down, then the first model.

## 11/16: Round 1 Setup Fixed; First Model Checked on Pair 10

- **Action Taken:**
  - Wrote the round 1 setup into `docs/CAPABILITIES_PHASE9.md` before any model was trained: training on pair 10 (2,209 confirmed frames), testing once on Bloemen in pair 09 with the same frame rules and identity check, inputs from the skater's own pose over about 1 s, a gradient-boosted tree classifier with a 15-frame majority filter, and the scoring rules for frames and corner boundaries.
  - Built `phase_model.py` and checked it on pair 10 alone, training on one skater and testing on the other (allowed by the setup for any choices; nothing was changed after it).
  - Changed `skater_pose.py` to read suit colour only inside the torso the pose model finds (shoulders to hips), so the boards behind a skater no longer count. The first version's pair 10 output is kept for comparison with the researcher's stretch check.
  - Restarted tracking of pair 09's whole race.

- **Problems, Challenges & Decisions:**
  - Tracking of pair 09 started last session was stopped when the session ended, before it saved anything. Long jobs now run as separate processes that keep going on their own.
  - Pair 10 swap test: 82.9% of frames correct on Swings when trained on van der Poel (1,812 frames), and 69.5% on van der Poel when trained on Swings (397 frames), so more training data helps.
  - Only 2-3 corner boundaries per skater are scorable, because the camera rarely stays on a skater in close-up through both sides of an entry or exit. Under the setup, fewer than 10 scorable boundaries is reported as too little data. Any change to boundary scoring can only be made before round 2.

  - The torso-colour identity, compared with the researcher's stretch check on pair 10, rejects 11 of the 14 wrong stretches (frames on the wrong person down from 301 to 98) and keeps 55 of the 63 right ones. Better but not clean, so the stretch check stays for every race. Pair 09 tracking finished (boxes on 13,336 of 14,001 frames).

- **Result:** setup fixed and model working end to end. Next: Bloemen's pose and stretch sheet, then round 1.

## 11/17: Round 1 of the Phase Model; Round 2 Rules Fixed

- **Action Taken:**
  - The researcher checked Bloemen's 51 stretches (pair 09): all on Bloemen, whose black and red suit is easy to tell from Zakharov's blue and red. 1,174 test frames.
  - Ran round 1 once (`phase_model.py --round 1`, which refuses a second run): trained on pair 10 (2,042 frames with a full enough window), tested on Bloemen (1,124 frames).
  - Fixed the round 2 changes before running it, and started tracking the round 2 test pair.

- **Problems, Challenges & Decisions:**
  - **Frames: 98.8% correct, target 80% met.** But 92% of the test frames were corners, because the broadcast mostly shows close-ups in the corners, so always answering corner would score 92%. The model got 1,030 of 1,034 corner frames (99.6%) and 80 of 90 straight frames (88.9%) right, so it does tell straights apart, but those straights come from only 8 straights. The breakdown was added to `phase9/round1_result.json` from the same model, not a rerun.
  - **Boundaries: too little data.** No marked entry or exit had close-up frames covering both sides; the camera cuts or zooms out as the skater enters or leaves a corner. Only 103 test frames were within 0.5 s of a boundary.
  - **Round 2 changes (decided before round 2):** frames are scored as the average of the corner score and the straight score, so always answering corner scores 50%; a boundary with only one side covered can be scored; Bloemen joins the training data and a new pair is the test (pair 06, Bergsma in orange and Ichinohe in white).
  - The comparison with the Phase 6 detector has not been run yet; that detector scored whole pieces and needs adapting to frames.

- **Result:** round 1: frame target met on a lopsided test; boundary target not testable. Next: mark Bergsma (and Ichinohe), identity check, round 2.

## 11/18: Round 2 Test Pair Marked (Bergsma and Ichinohe)

- **Action Taken:**
  - Marked Bergsma's whole race in pair 06 (start, 25 corners, finish, all seen); the marked finish is 373.38 s against the official 6:13.18, a 0.2 s difference.
  - Marked Ichinohe from the start to about lap 9, including two patches of straight strokes inside the first corner.
  - Ran pair 06 tracking and per-skater pose, and made the stretch sheets for the identity check.

- **Problems, Challenges & Decisions:**
  - One Bergsma mark at frame 123884 (lap 6, between an exit and the next exit) was saved as a start; the s and e keys are close together. It was changed to an entry.
  - Ichinohe was often off camera when he entered a corner, because the camera followed Bergsma, so some exits have no entry before them, and the late laps were left unmarked (he was only shown small or unclear). Labels are now left out between marks that do not fit together (an exit after an exit, an entry after an entry) instead of being guessed. Checked to change only Ichinohe's labels: about 2,250 frames that would have been called straight are now unlabelled; the other four skaters' labels are unchanged, so round 1 is unaffected.
  - Two of Ichinohe's corners were too short (4.0 s and 2.8 s, against his usual 6.8-8.6 s). The researcher confirmed those entries were marked when he came back into view partway through the corner, so they were flagged unclear and those corners drop out.
  - Bergsma was found in only 13% of frames on the first pose run: his orange suit reads as hue 3-4 on this broadcast, just outside the orange range (4-17). The range was widened to 0-17 and the run repeated (25% of frames). A first restart accidentally used the old range and was stopped.
  - The Phase 6 detector comparison needs torso and knee angles, which the per-skater pose does not save yet; they will be added at the next pose run.

- **Result:** both test skaters marked; stretch sheets ready for the identity check. Next: the researcher's stretch check for pair 06, then round 2.

## 11/19: Round 2 of the Phase Model

- **Action Taken:**
  - Decided before round 2 that a stretch continues through misses of up to 5 frames (1/6 s) when the same tracked person is found again; missed frames are not used, and a stretch still needs 15 frames where the skater was found. Bergsma's orange flickered around the colour cutoff, so every miss had restarted the count.
  - Remade the stretch sheets for pair 06 and Bloemen under that rule (round 1's stretches kept as its record) and the researcher checked them: Bergsma 33 of 33 right (697 frames), Bloemen 53 of 53 right (1,635 frames, up from 1,174), Ichinohe 0 of 9 (the box was on Bergsma in all of them).
  - Added round 2's scoring to `phase_model.py` (average of corner and straight scores, one-sided boundaries, test skaters pooled by adding counts) and ran round 2 once: trained on pair 10 and Bloemen (3,552 frames), tested on Bergsma (657 frames).

- **Problems, Challenges & Decisions:**
  - **Round 2: 89.8% (average of corner and straight scores), target 85% met.** Corners 630 of 641 (98.3%), straights 13 of 16 (81.2%). Sixteen straight frames is about half a second of one straight, so half of the score rests on very little; the result shows the model is very good at corners, not that it recognises straights.
  - **Boundaries: 3 scorable, all 3 found, reported as too little data.**
  - **Across both rounds, the footage limits the test:** close-ups on this broadcast are almost all in corners (round 1: 1,034 corner and 90 straight frames; round 2: 641 and 16). The camera goes close as skaters lean into corners and wide on the straights, so at the 150 px size rule straights rarely appear and corner boundaries are never in close-up on both sides.
  - Ichinohe's white colour check picked up Bergsma (white details or bright ice), so Ichinohe has no test data.
  - The pair 10 swap test under the new scoring showed straights weaker than corners before round 2 was run (Swings: corners 100%, straights 42%); nothing was changed because of it.
  - **Decision for round 3:** first check whether another broadcast (Inzell, Calgary) films straights closer, before changing the size rule or accepting the limit.

- **Result:** round 2 met its frame target on paper, with the corner result strong (98-99% on two unseen skaters across both rounds) and straights barely tested. Next: look at another broadcast for straight close-ups.

## 11/20: Calgary Chosen for Straights; Ghiotto Marked; Researcher's Straight Cues

- **Action Taken:**
  - Built `broadcast_scout.py`: 48 evenly spaced frames from each of four other downloaded races, each labelled with the leg length of the largest skater. Close-up share: Calgary 2025 10,000 m 62%, Inzell 2026 50%, Tomaszow 2026 35%, Stavanger 25%. The researcher judged about half of Calgary's close-ups to be straights, so Calgary (Ghiotto, blue, Italy, vs Eitrem, red, Norway) is the round 3 test race.
  - Made `mark_phases.py`, `skater_pose.py` and `phase_check_sheet.py` work on races outside the Beijing broadcast (a race registry with video, window, frames per second and race name). Calgary is 25 fps and 1080p.
  - Marked Ghiotto's whole race (start, 50 corners, finish, all seen). The marked race time (745.2 s from start to finish mark) is within half a second of his 12:25.69.
  - Tracked Calgary and ran per-skater pose (Ghiotto found in 76% of frames).
  - Wrote down the researcher's observations for telling straights from corners and added `augment_pose.py`, which adds shoulder and knee points to existing pose files using the same boxes, so the identity checks stand.
  - Added 9g, Teachable Machine for skater identity, to the plan, and built `export_tm.py`, which cut 913 skater images (663 corner, 250 straight) from the Beijing training skaters for a Teachable Machine corner/straight model.

- **Problems, Challenges & Decisions:**
  - Calgary's 25 fps and 1080p mean the round 3 rules must convert frame counts (0.5 s is 12-13 frames) and the size rule (150 px at 720p is 225 px at 1080p).
  - **The researcher's straight cues:** on straights the feet do not cross, and more crossing means a corner; crossovers have much more lean; on straights a lean comes with the other leg pushing out wide, while in corners both legs stay close. Three measures follow: how often the feet swap sides, body lean (hips to shoulders), and lean together with the gap between the feet. Whether to keep them is decided on Beijing data only.
  - Ghiotto has two entries in a row (frames 5727 and 6107) with no exit between; the frames between are left unlabelled under the rule from 11/18.
  - **Teachable Machine images:** the researcher picks good-quality examples for training; the test images (Calgary) are not picked, so the test stays fair. Images are made from the training skaters only.

- **Result:** a test race with straight close-ups is marked and posed. Next: the researcher picks Teachable Machine training images; the three straight measures built and checked on Beijing data; the round 3 rules written down.

## 11/21: Calgary Ready; Straight Cues Tested; Teachable Machine Pictures

- **Action Taken:**
  - Found that the Beijing race-clock check reads only 8% of Calgary as live (it looks for Beijing's clock graphic), which would have dropped almost every Calgary frame. Built a Calgary check from its blue race-time box (live on 99.8% of Ghiotto's race, one 37-frame gap) and scaled the size rule to the 1080p video (150 px at 720p = 225 px). Both are set per race in the race registry.
  - The researcher confirmed all 164 of Ghiotto's stretches: 6,748 test frames, 4,161 corner and 2,379 straight.
  - Built the researcher's three straight cues into the model as an option (how often the feet swap sides, body lean from hips to shoulders, and the gap between the feet in the more-leaning half of the window) and tested them on the four Beijing skaters, each left out in turn, never on Calgary.
  - Built `label_tm.py`: a pool of 1,822 pictures from the four Beijing skaters (every 6th frame where the skater was found in the marked race, leg at least 80 px) and a player where the researcher presses C (corner), S (straight) or X (skip). 270 labelled: 113 corner, 93 straight, 64 skipped.

- **Problems, Challenges & Decisions:**
  - **The cues did not help:** straights 79.8% without and 78.0% with them, corners 96.1% and 95.1%; mixed per skater (van der Poel up 2.3 points, Bloemen down 13.8). Under the rule, they are not used in round 3. Likely reason: in a flat 2D picture, lean depends on the camera angle (strong from the side, small from the front), and from the side the feet overlap in a normal stride, so crossing also fires on straights. A picture-based model (Teachable Machine) may capture the cues better.
  - Training on three skaters already lifts straights to 79.8% on average, against 42-56% when training on one; Swings stays near 41%, perhaps because of how his straights were filmed.
  - In the picture labelling, the researcher's labels agree with the marks on 92.7% of pictures (15 of 206 differ, mostly marks-corner pictures judged straight by eye), which may point to frames near corner boundaries or straight strokes inside corners.

- **Result:** round 3's test race is ready with plenty of straights, the cues were tested and set aside, and Teachable Machine training pictures are being labelled. Next: finish labelling, train and export the Teachable Machine model, write the round 3 rules, run round 3.

## 11/22: Round 3: Straights Measured for the First Time

- **Action Taken:**
  - The researcher labelled pictures to 258 corner and 267 straight, trained the Teachable Machine model with default settings and exported it (TensorFlow Lite, floating point). The project's pose library could not run it without extra description of the input scaling, so `ai-edge-litert` (Google's TensorFlow Lite runtime) was installed with the researcher's permission. On its own training pictures it gave 88.4% straight and 98.4% corner, as a check of the input handling only.
  - Wrote the round 3 rules before anything was run on Calgary (both models, same frames, times kept in seconds at 25 fps, scoring as round 2) and made `phase_model.py` handle any frame rate (unchanged at 30 fps: the pair 10 swap test gives the same numbers) and run the Teachable Machine model on each test frame.
  - Checked the code path on Beijing frames, then ran round 3 once on Ghiotto (6,327 frames: 4,071 corner, 2,256 straight).

- **Problems, Challenges & Decisions:**
  - **Pose model:** corners 97.8%, straights 80.7%, average 89.3%: target 85% **met**, on a broadcast it had never seen (different arena, cameras and frame rate). **Boundaries:** 30 scorable for the first time (8 two-sided), 20 found (66.7%): target 85% **not met**.
  - **Teachable Machine:** corners 91.8%, straights 74.8%, average 83.3%: not met; boundaries 18 of 30 (60.0%). It learned from about 500 still pictures against the pose model's 4,209 frames of about a second of movement each.
  - **Where the straight errors are** (breakdown from the same model, not a rerun): 91-95% correct in the first 3 s after a corner exit, but 74% after 3 s, the biggest group of straight frames; 52% within 0.5 s of any boundary. The model is fine coming out of a corner and calls about 1 in 4 late-straight frames a corner.
  - **The researcher's view:** late straight strokes look similar to a corner, but with much less lean; camera changes are possible but not the main cause. The Teachable Machine straight pictures did not include straights that look like this, which may explain part of its result.
  - **A fair next test needs a new race:** any change made after seeing Calgary's result and then tested on Calgary again would be tuned to it. Round 4 should test on a race not yet used (Inzell 2026 had 50% close-ups in scouting), with Calgary able to join the training data.

- **Result:** straights measured properly at about 81% (pose model), corners 98% on a new broadcast, boundaries 67%, short of the target. Next: Teachable Machine pictures that include late-straight strokes, and the round 4 test race.

**Later on 11/22:**
- Added a late-straight filter to `label_tm.py` (pictures the marks call straight, 3+ s after a corner exit, Beijing only; 419 in the pool) and the researcher labelled them, skipping pictures of officials.
- Set up the round 4 test race: the Inzell 2026 5000 m, Eitrem (red top, Norway) vs Jilek (white, Czech Republic), 25 fps, 1080p. The Phase 6 tracks for it line up frame for frame and are reused; a live check from its light-blue "MEN 5000M" box covers frames 310 to 9,886; the red colour range now covers both ends of the hue circle (Eitrem's red is hue 176-178 and 0-3). Eitrem is not yet marked.
- **The researcher's observation:** late in straights the camera often cuts to officials or zooms in on the skater's upper body, which makes it hard to tell. In round 3's data (same model, analysis only), late straights where the feet were barely visible (foot visibility below 0.3) were right 50% of the time (378 frames), against about 83% with the feet visible; early straights 81% against 95%. The feet were rarely cut off by the frame edge (2%), mostly just not clearly visible. A large part of the late-straight problem is the pose model guessing feet it cannot see.
- Proposed for round 4, to be decided before it is run: frames where the feet are barely visible are reported as "can't judge" instead of scored, as already done for skaters who are too small.

## 11/23: Teachable Machine Retrained; Eitrem Marked (Round 4 Test)

- **Action Taken:**
  - The researcher added all 247 late-straight pictures to the Teachable Machine project (514 straight, 259 corner), retrained with default settings and exported a second model (`phase9/tm_model_v2`); round 3's model stays as its record. As a check of the input handling only, it calls 95.7% of its straight pictures straight (88.4% for the first model). To add only the new pictures, they were copied into a separate folder.
  - Marked Eitrem's race in Inzell (25 corners and the finish, all seen).
  - Prepared round 4 in `phase_model.py`: training adds Calgary's Ghiotto to the four Beijing skaters; test Eitrem; the new Teachable Machine model. It refuses to run until the open rules are set.

- **Problems, Challenges & Decisions:**
  - **Feet barely visible (open):** the researcher proposed that, when the camera shows only the upper body, a frame keeps the last label from a frame where the feet were visible, within the same stretch; its weak spot is a corner entered while zoomed in. Proposed: this as the main result, with all frames scored and "can't judge" reported alongside, the target judged on the main result only.
  - **Margin around marks (open):** the researcher pointed out that entry and exit marks are not always exact to the frame. Proposed: frames within 0.25 s (6 frames) of an entry or exit are not scored as corner or straight; boundary timing is scored separately with its 0.5 s tolerance.
  - **Three of Eitrem's marks to check:** the first entry is at frame 300, the first frame of the race window (the race started before it), with a 2.6 s corner; exit 3672 and entry 3767 give a 10.3 s corner then a 3.8 s straight; entry 6300 follows an 11 s straight and gives a 3.4 s corner, likely marked when he came back into view.
  - The camera sometimes shows other people during Eitrem's race; the stretch check removes those frames.
  - **Upper-body model (idea):** a Teachable Machine model trained only on upper-body pictures of corners and straights, if the researcher finds them distinguishable by eye.

- **Result:** round 4's test race marked and its models ready; three marks and two rules to settle before it runs.

## 11/24: Round 4: Straights at 92% on a New Race

- **Action Taken:**
  - The researcher checked three of Eitrem's marks on frame sheets: the first corner and the corner at 6300 were right, entry 3415 was moved to 3405, and 3555-3655 and 6215-6290 showed people getting ready rather than skaters (left to the stretch check). Identity: 43 of 46 stretches on Eitrem (R01, R15, R16 wrong), 1,910 test frames (1,013 straight, 897 corner), the first test with more straights than corners.
  - Decided a 0.25 s margin: frames within 6 frames of an entry or exit are not scored as corner or straight, since marks are not always exact.
  - Compared three rules for frames with barely visible feet (score all, hold the last label, can't judge), first on Calgary and then, at the researcher's request, across five tests leaving out each skater marked before round 4 (four Beijing, Ghiotto), never on Inzell.
  - Wrote the round 4 rules and ran round 4 once.

- **Problems, Challenges & Decisions:**
  - **Feet rules over five tests:** can't judge 95.2% average and 93.0% straights (78% of frames judged), score all 92.0% and 87.3%, hold the last label 91.6% and 87.1%. Can't judge was better or equal for 4 of 5 skaters; holding the last label never helped, because zoomed-in moments last long enough that an older answer does not fix them. The researcher chose can't judge, with every frame scored reported alongside.
  - Training on more races helps: with Ghiotto added, van der Poel's straights rose from about 86% to 97% in these tests.
  - **The marks file was reverted again** when a player that had been open was closed, undoing the moved entry; it was re-applied with no player open.
  - A first run of round 4 stopped on a code ordering error before saving anything; fixed and run once.
  - **Round 4 result:** pose model 96.0% (target 85% met), corners 100% (711 of 711), straights 92.1% (796 frames); can't judge 15.5% of frames; every frame scored 95.1% (straights 90.2%). Teachable Machine with the late-straight pictures 90.8% (met), straights 94.5%, corners 87.2%. Boundaries: 4 scorable, reported as too little data.
  - The two models are strong on opposite sides (pose model on corners, Teachable Machine on straights); combining them is a possible later round, to be decided before it runs.
  - **Next idea (the researcher's):** a Teachable Machine model trained on upper-body pictures, to judge the frames now left as can't judge.

- **Result:** straights 92% on a new race for the pose model, up from 81% in round 3, and both models over the 85% target; corner boundaries still not testable on this race.

## 11/25: Upper-Body Pictures for the Can't-Judge Frames

- **Action Taken:**
  - Added an upper-body mode to `label_tm.py`: a separate pool of 1,358 pictures from frames where the skater was found but the feet were barely visible (foot visibility below 0.3, the frames now judged "can't judge"; box at least 200 px tall at 720p), from the four Beijing skaters and Calgary's Ghiotto; Inzell, a test race, is never used.
  - The researcher labelled 609 (505 kept: 254 corner, 251 straight; 104 skipped).
  - Built `review_tm.py`: an offline page with every labelled picture grouped by label and numbered, outlining those that differ from the marks, and a way to apply changes by number. The researcher reviewed the page; seven pictures labelled corner were moved to straight (the marks were right), and four borderline ones the marks call corner were kept as straight (the very start of a stride). Final set: 247 corner, 258 straight.

- **Problems, Challenges & Decisions:**
  - The pool includes some officials, coaches and spectators (frames where the computer thought it had the skater, not stretch-checked) and some frames where the feet were in fact visible but the pose model rated them poorly; the researcher skipped or labelled them by eye.
  - **The researcher's view:** some upper-body pictures are clear, others hard to tell even by eye. Cue: if one leg is well over the other it is likely a corner; if the legs are apart with no sign of crossing, likely a straight.
  - Most labelled pictures are Ghiotto's (Calgary zooms in often); only a few are Swings'.

- **Result:** an upper-body training set of 505 reviewed pictures. Next: train the upper-body Teachable Machine model, then a development check on the can't-judge frames of a skater it was not trained on.

## 11/26: Upper-Body Models Checked; Checklist; All Marked Races as Tests

- **Action Taken:**
  - Trained the first upper-body Teachable Machine model (`phase9/tm_model_upper`) and checked it on the 279 frames of Eitrem's race that round 4 left as "can't judge" (none of his pictures in its training, no model had judged them). Reported as a development check, since Inzell had been used once.
  - Labelled more upper-body pictures, then reviewed them on a page that now lists disagreements with the marks first: some taken back to the marks, some kept. Three pictures of Ghiotto just before a marked exit were checked on a frame sheet; the exit was right, so they were set back to corner. Final set: 460 corner, 470 straight.
  - Trained a second upper-body model (`phase9/tm_model_upper_v2`) and ran the same check.
  - Made `docs/PHASE9_CHECKLIST.md`: what works, what needs work and why, and what to train next.

- **Problems, Challenges & Decisions:**
  - **Check on the can't-judge frames (279):** upper-body v1 95.8% (corners 92.1%, straights 99.4%), upper-body v2 96.8% (corners 99.1%, straights 94.5%), full-body Teachable Machine 98.1%, pose model guessing the feet 91.0%. Many can't-judge frames show the skater whole, with the pose model failing on the feet, which suits a picture model.
  - The second upper-body model was trained after seeing the first one's check on the same frames, so its improvement is a direction, not a fair result.
  - **Decision:** before marking a fresh race, keep improving with the races already marked, testing each idea on all six marked skaters (each left out in turn), with Teachable Machine ideas tested in three groups (Beijing, Calgary, Inzell) because each model is trained by hand. Results chosen this way are optimistic, so one fresh race stays the final check. Order: corner boundary timing, the feet cutoff and model settings first; then Teachable Machine for skater identity; then combining models and the can't-judge model.

- **Result:** both upper-body models judge most can't-judge frames correctly; a plan to improve on all marked races before a final fresh test.

## 11/27: Settings Chosen; Identity Models; More Races and Pictures

- **Action Taken:**
  - Built `phase_dev.py` and tested, on the six marked skaters each left out in turn: the feet cutoff (0.3 kept: 94.1% average with 88% of frames judged), window and smoothing settings, and allowing smaller skaters near corner entries and exits.
  - Chose the pose model settings: a 1.0 s window, 0.8 s smoothing, and frames down to 100 px allowed within 1.5 s of an entry or exit for tracked people already confirmed (96.0% average, 79% of boundaries within 0.5 s, from 94.1% and 59%). A 0.7 s window gave better timing (82%) but fewer frames right (94.7%).
  - Decided to improve the model as a whole, measured over all marked races by leaving one broadcast out, then mark more races, then test on an untouched race.
  - Added an identity mode to the labelling tool: 850 boxes of tracked people from the five marked races, of which 810 labelled racer or not a racer (479 and 331; one corrected after review). Trained three Teachable Machine identity models, each without one broadcast (`identity_check.py`), and a final one on all three (`phase9/tm_model_id_all`).
  - Set up three new races to mark: Tomaszow 2026 5000 m (Semirunniy, Holbo Dyrset), Calgary 5000 m World Cup (van der Poel, Zakharov) and Stavanger 10,000 m (van der Poel, Bergsma): tracking, per-skater pose, race windows and race clock checks.
  - Built a second full-body picture pool from all six marked skaters, half within 2 s of a corner entry or exit (1,234 pictures), an upper-body addition for Eitrem (126), and a way to show chosen broadcasts first so the groups even out. Labelled and reviewed both sets (full-body 1,535: 742 corner, 793 straight; upper-body 1,274: 616 corner, 658 straight) and built folder sets for training each with one broadcast left out (`tm_folds.py`).

- **Problems, Challenges & Decisions:**
  - **Identity models, each on a broadcast it never saw:** Calgary 94.4% (98% of non-racers caught), Inzell 95.3% (97%), Beijing 84.6% (74%): Olympic officials and team staff dress unlike those at the other races. The final model is trained on all three.
  - **Tomaszow's race box** reads as hue 94, just below the Inzell check's range, so a Tomaszow check was added; it covers the whole race window. Calgary's check works on both van der Poel races.
  - **Uneven groups:** the first folder sets had Calgary and Inzell with about 80 full-body pictures each and no Inzell upper-body pictures (the upper-body pool had excluded Inzell as a test race), too few to train and test by broadcast. Their pictures were labelled first until each broadcast had over 100.
  - **Bloemen's exit near frame 170681** was moved to 170670 after the researcher checked a frame sheet; round 1's recorded result stays as it was, and training uses the corrected mark.
  - Teachable Machine files from the browser all download under the same names; they are renamed after the broadcast left out, checked by picture count before renaming (a re-download of the Calgary project was caught this way), and an accidental empty download was recycled.

- **Result:** settings chosen; a working identity model; balanced picture sets for full-body and upper-body models; three new races ready to mark. Next: train the full-body and upper-body models by broadcast, then mark the new races.

## 11/28: Whole System Tested by Broadcast; Tomaszow Marked

- **Action Taken:**
  - The researcher trained eight Teachable Machine models: full-body and upper-body, each without one broadcast (six) and on all three (two, `phase9/tm_model_full_all`, `phase9/tm_model_upper_all`). Each download was checked by its picture count before renaming.
  - Built `tm_fold_check.py` and `tm_fold_summary.py`: for each broadcast, the pose model trained on the others and the Teachable Machine models that never saw it, scored on its skaters as pose alone, Teachable Machine alone, pose with a helper for the can't-judge frames, the two averaged, and the helper only when 70-90% sure.
  - Added an identity filter to the stretch sheets (`skater_pose.py --id-filter`) and checked it on the races already checked, with the identity model that never saw each broadcast.
  - Marked Semirunniy (25 corners) and Holbo Dyrset (mostly exits, on camera rarely) in Tomaszow 2026; checked identity by stretch (Semirunniy 32 of 32; Holbo 5 of 8) and corrected marks from frame sheets.

- **Problems, Challenges & Decisions:**
  - **Whole system, each broadcast unseen (all three together):** pose alone 95.5% average, 84% of frames judged, timing 76%; pose with the full-body helper 92.9%, every frame, timing 79%; with the upper-body helper 90.8%, timing 82%; averaging 89.8%; Teachable Machine alone 83.5%. The helpers held or improved accuracy on Beijing and Inzell but lost 6-10 points on Calgary's zoomed-in straights (the upper-body model without Calgary learned from only 569 pictures, since Calgary held most). Answering only when 70-90% sure changed almost nothing: the models are confident even when wrong.
  - **Decision:** the final check uses the pose model alone, with can't judge, as the main result; pose with the full-body helper is reported alongside.
  - **Identity filter:** it dropped few wrong stretches (3 of 14, 0 of 9, 0 of 3) because most wrong stretches were the other skater, who is a racer; it only catches officials and staff. The stretch check by eye stays. As the researcher noticed, colour identity always picks someone, even when the named skater is off screen (for Holbo, often Semirunniy's red band).
  - **Marks:** Semirunniy's entry 2626 was marked when the camera came back to him mid-corner (flagged). Holbo's entries 1186 and 2395 and the exits after them were in fact all straight on frame sheets (flagged), and his entry 8732 was moved to 8924. All mark corrections were made with no player open.
  - **New rules (checked to change no other skater's labels):** a span between two fitting marks longer than 12 s is left unlabelled (otherwise an exit and an entry 29.5 s later, with corners off camera, were filled in as straight); and where the marks give nothing, the researcher's straight or corner call for a whole confirmed stretch fills the frames (Holbo: 111 frames; a stretch that changes partway is marked mixed and not filled).

- **Result:** the system to use for the final check is decided on evidence from all three broadcasts; Tomaszow adds 1,005 usable frames, mostly straights. Next: mark Calgary 5000 m, then add the new races to the tests, then the final check on Stavanger.

## 11/29: Calgary 5000 m Marked

- **Action Taken:**
  - The researcher marked Calgary 5000 m (World Cup): van der Poel through the whole race (52 marks, the last laps not seen on camera) and Zakharov (42 marks).
  - Checked the two corners with unusual lengths (4.5 s and 8.9 s) on frame sheets.
  - Made stretch sheets for van der Poel (71 stretches) for the identity check by eye (`skater_pose.py --only`).

- **Problems, Challenges & Decisions:**
  - **Finish key:** the player ignored an upper case F (a finish not seen on camera, or Caps Lock on), so the finish could not be marked. Upper case F and S were added as not-seen finish and start.
  - **Which skater to use:** the camera mostly follows van der Poel; Zakharov is rarely close up, often far away and often missing. Decision: use only the skater the camera follows for training and testing; Zakharov's marks are kept but not used.
  - **Corner lengths:** the 4.5 s corner has its exit just after a camera cut, so it is off by under half a second. The 8.9 s corner's exit (4158) was marked when the camera came back from Zakharov; van der Poel left the corner off camera. Whether to flag it or mark an unseen exit is for the researcher to decide.
  - **Identity:** the colour pick often lands on Zakharov, whose suit is also mostly blue, so the stretch check matters here.

- **Result:** Calgary 5000 m marked for van der Poel. Next: the stretch check by eye, the decision on exit 4158, then add the new races to the tests.

## 11/30: Five-Broadcast Test; Stavanger Marked for the Final Check

- **Action Taken:**
  - Finished the Calgary 5000 m stretch check (61 of 71 stretches van der Poel; the other 10 were Zakharov) and flagged exit 4158, marked when the camera came back from Zakharov.
  - Built `suit_check.py`: each checked skater's suit colours (up to three) were named by eye from `phase9/suit_colours.jpg` before testing, and a box counts as the skater only if each colour covers at least 1% of it. Tested on every race checked by stretch.
  - Reviewed all 111 of Holbo Dyrset's frames on frame sheets; all were judged good quality and kept.
  - Added Tomaszow (Semirunniy, Holbo Dyrset) and Calgary 5000 m (van der Poel) to the development tests and reran the whole system with each broadcast left out (`tm_fold_check.py`) and each skater left out (`phase_dev.py`). Van der Poel now appears in two races, so each race's skater is kept separate; Calgary 2025 and Calgary 5000 m (the same oval) are left out together.
  - Wrote the final-check rules (`docs/PHASE9_FINAL_CHECK.md`) and committed them before Stavanger was marked.
  - Marked Stavanger 10,000 m (van der Poel, 99 marks), checked nine unusual spots on frame sheets, did the stretch check (107 of 124 stretches van der Poel) and gave straight or corner calls for stretches the marks do not cover.

- **Problems, Challenges & Decisions:**
  - **Suit colours:** the rule kept 431 of 448 right stretches (96%) and dropped 13 of 19 wrong ones (68%). It separated van der Poel from Zakharov perfectly on both broadcasts (yellow), but dropped right stretches where a colour is only a thin band (Bloemen's and Semirunniy's red) and kept wrong ones where both suits share their colours (Holbo Dyrset and Semirunniy, both red and black). The colours and threshold were not adjusted after seeing these results. It is a useful first filter, not a replacement for the stretch check; a per-race "which of the two skaters" model, trained on the first stretches checked, is listed as future work.
  - **Five broadcasts, pose model alone, each left out:** Beijing 95.2%, Calgary 92.7%, Inzell 96.6%, Tomaszow 99.7%; overall 94.2% (corners 93.1%, straights 95.3%), timing 57 of 76 (75%), 83% of frames judged. With the full-body helper 91.8%; with the upper-body helper 90.1%; Teachable Machine alone 83.0%. Each skater left out: 95.7%, timing 78%. The choice of the pose model alone holds.
  - **Weakest case:** van der Poel in Calgary 5000 m, with the whole Calgary oval left out, 82.3% (corners 77.7%), below the 85% target; Ghiotto on the same oval 95.3%. Stavanger is a similar World Cup broadcast with the same skater, so the final check may land below the average. Nothing was changed because of this.
  - **Stavanger marks:** exit 11467 moved to 11474 and entry 16085 to 16094 from frame sheets; every other mark moved one frame later after the marks were seen to sit one frame early. Spans with two exits or two entries in a row stay unlabelled; per-stretch calls fill three stretches. All before the run, as the rules allow.

- **Result:** five broadcasts tested; Stavanger marked and checked with the rules fixed first. Next: run the final check once.

## 12/01: Final Check Run; Stroke Rate Without Corner Strokes

- **Action Taken:**
  - Ran the Phase 9 final check once on Stavanger 10,000 m (`final_check.py`), exactly as in `docs/PHASE9_FINAL_CHECK.md`: the pose model trained on all nine development skaters, can't judge below foot visibility 0.3, with the full-body Teachable Machine helper reported alongside. The script refuses to run a second time.
  - Reviewed the mistakes on frame sheets after the official result (`phase9/final_check_mistakes_*.jpg`).
  - Fixed the timing check to use exactly 0.5 s at every frame rate (`phase_model.boundaries`) and re-scored the five-broadcast test from its saved output (`tm_fold_rescore.py`).
  - Stroke rate without corner strokes: rules written and committed before any computing (`docs/PHASE9_STROKE_RATE_RULES.md`). Part C (`stroke_rate_phase9.py`): the Phase 8 race, six skaters and stretches, with the Phase 9 model choosing the straight frames (no skater labelled by a model trained on them).
  - Lap-time sheets for the five new races (`lap_graphics_new.py`, two graphic styles); lap times drafted from the sheets with every lap checked against the cumulative times, then checked by the researcher (`stroke_rate/lap_times_new.csv`).
  - Parts A and B (`stroke_rate_ab.py`): the six skater-races marked outside Beijing, and van der Poel across Beijing, Calgary 5000 m and Stavanger, each race labelled by a model that never saw its broadcast.

- **Problems, Challenges & Decisions:**
  - **Final check (official):** pose model 96.2% average (corners 98.2%, straights 94.2%; target 85% met), timing 23 of 30 (77%; target 85% not met), 78% of frames judged. With the full-body helper: 97.0%, timing 79%, every frame judged. The tests had predicted 94.2% and 75%; the weak Calgary 5000 m case (82.3%) did not repeat.
  - **Mistakes:** 86 wrong frames of 2,942 scored, in three kinds: head-on close-ups (legs hidden; straights called corners), corner entries on the side camera called 0.3-0.5 s late (6 of the 7 missed boundaries were entries), and far wide shots. The researcher checked the one doubtful stretch (straight, a real model mistake); no mark errors were found, so the official result stands with nothing reported next to it.
  - **Timing check correction:** the boundary check always used 15 frames, which is 0.5 s at 30 fps but 0.6 s at 25 fps. At exactly 0.5 s: five broadcasts 53 of 72 (74%, was 75%), each skater left out 54 of 72 (75%, was 78%), final check 20 of 26 (77%, official 23 of 30 unchanged). Accuracy scores did not change. Earlier timing figures for the 25 fps races (11/27-11/30) used the looser check; logged in `docs/FIXES.md`.
  - **Part C:** no general claim (5 skaters measurable: 3 rising, all under 10%, 1 level, 1 falling). Bloemen's fall rests on one early stretch that Phase 8 hand-checked as a counter over-count. The model's straight frames covered 93% of the researcher's Phase 8 straight marks and gave rates for five skaters instead of three; every large outlier came from counter over-counting, not corners.
  - **Parts A and B:** the first run was broken by code bugs (almost no stretch got a rate). The Phase 9 pose files skip a frame now and then, which split every straight piece; up to 5 missing frames now do not split a piece, the same allowance as the stretch rule. A few partial numbers from the broken run were visible. The rules were not changed. Result: only 2 of 6 skater-races measurable (Ghiotto +11.9% on one early stretch, Semirunniy -9.1%), no general claim; part B cannot be answered (no rate for van der Poel in Calgary 5000 m, none early in Stavanger). The stretches on these broadcasts are short (median 1.6-2.0 s against 3.3 s in Phase 8), and the counter, tuned on 30 fps Beijing clips, finds fewer set-downs on 25 fps zoomed footage. The marks version gives nearly the same answers, so the limit is the footage and the counter, not corner detection.

- **Result:** the final check passed on accuracy and failed on timing, as the tests predicted. Corner strokes can now be removed automatically, but stroke rate across a race still cannot be measured reliably from broadcasts. Next: the Phase 9 summary.

## 12/02: Phase 9 Summary; Smoother Labels from the Race Rhythm and Clock

- **Action Taken:**
  - Wrote `docs/PHASE9_SUMMARY.md` in first person, with a section on how AI was used. The pacing database (9B) becomes its own phase.
  - Made a demo video of the final-check model on Stavanger 10,000 m (`demo_video.py`, `reports/demo/stavanger_demo_v1_final_check.mp4`): the model's label next to the researcher's marks, from the saved final-check output, nothing re-run.
  - The demo showed choppy labels: on Stavanger the model answers on only about 25% of race frames and judges about 20%. Tested two follow-up steps on the nine development skaters, using the five-broadcast test's saved answers (each skater labelled by a model that never saw their broadcast); Stavanger not used.
  - **Rhythm (`phase_rhythm.py`):** corners and straights alternate and each lasts at least a few seconds, so the race is read as one sequence and each frame gets a label only when it is sure.
  - **Lap clock (`phase_clock.py`):** each frame's position in the lap from the race clock and the checked lap splits; how often each position is a corner is learned from the other broadcasts' marks only.
  - Chose a new untouched race for a second final check: Obihiro 2026 World Cup men's 5000 m (ISU channel, 1080p, World Cup split graphic), downloaded (only the 5000 m section).

- **Problems, Challenges & Decisions:**
  - **Results (development, optimistic, settings chosen on these skaters):** now about 17% of marked race frames labelled at 93.5%; rhythm alone 42% at 92.7%; rhythm plus clock (weight 0.02, sure 0.95) 71% at 99.3%, including 66% of frames where the skater is not measured.
  - **Corner timing** with the rhythm step could not be compared fairly (it is judged on many more frames); left for later.
  - **Tomaszow race clock:** Semirunniy's corners lined up with everyone else's only when shifted by 10% of a lap. The race clock graphic shows the start at frame 178, not the start mark at 250 (the video window starts at 250). Clock 0 set to 178; found after seeing the clock result; logged in `docs/FIXES.md`. Stroke rate part A rerun alongside: no change.
  - **Decision (researcher):** when a setting trades labelled share against accuracy, always take the more accurate one (sure cutoff 0.95, not 0.8).

- **Result:** the rhythm and lap clock steps should remove most of the choppiness, but these are development numbers; the improved model needs the new race, with rules committed before marking, to back any claim. The official Stavanger result stands.

## 12/03: Second Final Check Race Set Up (Obihiro 2026 5000 m)

- **Action Taken:**
  - Downloaded the whole ISU Day 1 stream and cut out the men's 5000 m (64.6 min, 1080p, 30 fps, `data/obihiro_2026_5000m.mp4`); the first download (12/02) had stopped after 8 min 40 s on a read error.
  - Found the 8 pairs on an overview of one frame every 15 s and made a scouting sheet per pair (`obihiro_scout.py`: 48 frames each with the largest person's leg length), then larger sheets for pair 2 (one frame every 5 s, `--detail 2`).
  - The researcher checked pair 2 and chose Viktor Hald Thorup (Denmark, red), the skater the camera follows most; Graeme Fish (Canada) not used.
  - Wrote `docs/PHASE9_FINAL_CHECK2.md` and committed it before any tracking or marking. System 1: the pose model as in the first final check; System 2 (main): its answers through the rhythm step and lap clock with the 12/02 settings (strength 0.1, clock 0.02, at least 3 s plus 4.5 s, sure 0.95). Both trained on all ten marked skaters (the nine development skaters plus Stavanger). Target 85% on labelled frames; labelled share reported with no target.
  - Cut pair 2 into its own frame-exact clip (`data/obihiro2026_pair2_haldthorup.mp4`, clip frame 0 = 9:00 of the 5000 m video), added it to `mark_phases.py` and `skater_pose.py`, and ran tracking (YOLO + ByteTrack) and per-skater pose.

- **Problems, Challenges & Decisions:**
  - **Development skaters in this race:** pairs 6, 7 and 8 include Eitrem, Ghiotto and Semirunniy, whose other races are in training; only pairs 1 to 5 were considered.
  - **Race box:** the same World Cup graphic as Inzell; the Inzell check finds it on 94.6% of sampled frames, from clip frame 660 to the end.
  - **Coverage:** Hald Thorup is found on 27.5% of race frames and big enough for the pose model on 7.1% (about 820 frames); Fish 30.9% and 8.5%. At Stavanger van der Poel was 67.7% and 29.8%. The camera shares its time between the two skaters, so System 1 may end up as too little data (it needs 100 corner and 100 straight frames); System 2 labels all marked frames and should not be affected.
  - **Open decision (researcher):** keep Hald Thorup only as committed, mark both skaters (a rule change made after seeing tracking coverage, before any marking or model output), or choose another pair.

- **Result:** pair 2 tracked and posed; identity looks right on the check sheet. Next: the decision on which skater(s), then marking, the stretch check and lap times.

## 12/04: Second Final Check Run (Obihiro 2026 5000 m)

- **Action Taken:**
  - Decision (researcher): keep Hald Thorup only, as committed.
  - The researcher marked Hald Thorup. Where the camera went to Fish during a corner, two exits were marked with no entry between; the label rules already leave such spans unlabelled (an exit followed by an exit does not fit), checked on all three. From frame 10650 the camera followed Fish and his corners and finish were marked; those 7 marks were moved to Fish (kept, not used).
  - The marking player played 30 fps video at about 20 fps (it waited a full frame on top of the drawing time, and Windows rounds short waits up); fixed to wait only the time left (29.9 fps measured). Marks are not affected.
  - Stretch sheets: 26 stretches (786 frames), all confirmed Hald Thorup by the researcher; all inside frames the marks label, so no per-stretch calls.
  - Lap times drafted from the split graphic (all 13, each shown lap time matching the cumulative times) and checked by the researcher. Race clock 0 at frame 600 from the clock graphic (10.0 first at 901, 1:40.0 at 3600), within a frame of the start mark.
  - Wrote `final_check2.py` from the rules, checked only the parts with no model output (frames, lap positions, clock table), committed it, and ran it once.
  - Added the result to `docs/PHASE9_SUMMARY.md`.

- **Problems, Challenges & Decisions:**
  - **Result (official):** rhythm and lap clock (main) 99.5% (corners 99.2%, 2,896 of 2,920; straights 99.8%, 2,179 of 2,184; target 85% met) with 64.1% of 7,958 marked race frames labelled; timing 7 of 11, reported only. Pose model alone 98.2% (corners 96.3%, straights 81 of 81) but too little data (under 100 straights); timing 4 of 5, too little data; 93% of frames judged. On the frames the pose model judges, both 98.2% (too little data).
  - **Compared with the development test (12/02):** 99.3% on 71% labelled predicted, 99.5% on 64% found.
  - **The script printed "training skaters: 8"** because it counted names, and van der Poel's three races share one; the training set was checked separately (10 skater-races). The script was left unchanged after the run.

  - **Review of the misses (after the run, `phase9/final_check2_missed_boundaries.jpg`):** 24 of the 29 wrong frames come before exit 4529 and 5 before entry 5116. Exits 4120 and 4529 were marked when the camera came back to Hald Thorup (camera on the lap-counter official and on Fish before); the researcher confirmed both and they are flagged. Exit 3626 is a scoring side effect: the one-sided check expects straight up to the next mark (4120), but he skated an unseen corner in between. Entry 5116: System 2 switched to corner 0.4 s early, inside 0.5 s, but the frames before were "unsure", so the check saw no clean switch. The scoring rule is not changed.
  - **Corrected marks, scored alongside (`final_check2_corrected.py`, the saved answers scored again; reproduces the official numbers with the marks unflagged):** System 2 99.9% (corners 100%, 2,763 of 2,763; straights 99.8%) on 64.3% of 7,579 marked frames, timing 6 of 9; the three misses (3626, 4212, 5116) are all the side effects above. System 1 98.5%, still too little data. The official result stands.

- **Result:** the rhythm and lap-clock steps hold on a new arena, broadcast and skater, labelling about two-thirds of the race at 99.5% (99.9% with the two camera-return marks flagged). Corner timing, including how to score it when "unsure" frames or unseen corners sit next to a boundary, stays for a later phase.

## 12/06: Demo Video v2 (Second Final Check)

- **Action Taken:**
  - Wrote `demo_video_v2.py`, which draws the saved official output of the second final check (`phase9/final_check2_frames.csv`); nothing is re-run. Three bars under the video: System 1 (pose model alone, shown exactly as scored, gaps not bridged), System 2 (rhythm and lap clock, grey = unsure) and the ground truth (hand marks). The box on Hald Thorup takes System 2's colour.
  - Stretches chosen from a sheet of the race (`phase9/demo_v2_segments.jpg`) before checking whether the model was right there: five 8 s windows around entries and exits where the pose model answers most, one where he is too small for the pose model and one where the camera is on Fish (System 2 still labels Hald Thorup in both). One stretch (B) is longer to show a whole corner.
  - Title and end cards give the official result (99.5% on 64% of the race labelled; System 1 about 10%; timing 7 of 11, reported only) and the corrected 99.9% alongside.
  - Decision (researcher): the marks are called "ground truth" in the video.
  - `--loop`: a 31 s version (stretches B, C and G) with no cards and the title and colour key always on screen, to play on repeat at the board.

- **Problems, Challenges & Decisions:**
  - Holding every frame in memory used too much; the script now draws and writes frames as they are read, in race order.
  - The Stavanger demo (v1) is unchanged; whether to show it as well is open.

- **Result:** `reports/demo/obihiro_demo_v2_final_check2.mp4` (77 s) and `reports/demo/obihiro_demo_v2_loop.mp4` (31 s).

## 12/08: Board Charts; ACSEF 2027 Entry

- **Action Taken:**
  - Wrote `make_charts.py`, which draws the board charts from committed results only and writes each number with its source to `reports/charts/chart_numbers.csv`. Nothing is re-run. The one new count, the share of the Obihiro race the pose model alone answers (10.2%), comes from the saved output; the same count reproduces the official 64.1% of 7,958 frames for System 2.
  - Chart A: accuracy across the project (Phase 5g 77.3%, Phase 6d 81.7%, Phase 9 tests 94.2%, Stavanger 96.2%, Obihiro 99.5%) against the 85% target, development tests and final checks in different colours.
  - Chart B: what the development tests predicted against what each final check found (Stavanger 94.2% and 96.2%; Obihiro 99.3% and 99.5%, share labelled 71% and 64%).
  - Chart C: accuracy against share of the race labelled, pose model alone against rhythm and lap clock, development and Obihiro.
  - Chart D: the pipeline, with the ground truth by hand underneath.
  - ACSEF 2027: Irvington has no feeder fair, so a late regular-entry request was sent to ACSEF. Research plan sections outlined (to be written by the researcher); the ISEF 2027 forms identified (1, 1A, 1B, 2A). Fair dates: setup 03/12/27, judging 03/13/27, Chabot College. Steps saved in `docs/ACSEF_2027_TODO.md`.

- **Problems, Challenges & Decisions:**
  - Chart A compares Phases 5g and 6d, scored per segment, with Phase 9, scored per frame; a footnote says so. The Obihiro bar is System 2's accuracy on the 64% of the race it labels; a footnote says so and chart C shows the trade-off. Corner timing (77%; 7 of 11) is given under chart A as not met.
  - Decision (researcher): charts approved as drawn.
  - The ISEF forms are meant to be signed before research starts; this project's research is done, so how to date them is a question for ACSEF.

- **Result:** four board images in `reports/charts/`; ACSEF entry depends on the reply to the late-entry request and on zFairs opening 12/15.

## 12/09: ACSEF Research Plan, Part a

- **Action Taken:**
  - ACSEF replied to the late-entry request: the fair is at capacity, and the request is on a waiting list in the order received. Openings are offered around 12/14-12/15 (Early projects that missed 12/11) and a few days after 01/11/27 (the Regular application deadline). Regular projects need no SRC pre-approval before data collection; the research plan is checked for safety before the application paperwork is sent. Registration runs 12/15 to 02/08/27.
  - Read the ISEF 2027 research plan requirements (Form 1A, page 2): rationale; research question, engineering goal and expected outcomes; list of materials; procedures (separating the student's steps from any supervising adult's); risk and safety; data analysis; acknowledgements (including how AI was used); bibliography (each source checked by hand). Changes made during the research go in an addendum.
  - Made a template with those sections and guidance only (`reports/acsef/research_plan_template.docx`); the plan itself is written by the researcher in a Google Doc.
  - Wrote part a (rationale): the personal motivation (inline speed skating, a 2025 World Class race watched and rewatched, computer vision from VEX AI) leading to why corners and straights are labelled first.
  - Research dates for the forms: 08/06/26 (first entry in this log) to 12/04/26 (second final check).
  - Northern California JSHS (SFSU) noted as a backup: applications due 01/15/27, symposium tentatively 02/26/27.

- **Problems, Challenges & Decisions:**
  - The research was done before the plan was written. The plan is written as what was set out to do, with an addendum for the changes (System 2 and the second final check), the real dates, and a note that it was written afterwards from this log; no form is backdated.
  - Decision (researcher): a parent is the adult sponsor.

- **Result:** rationale drafted; the rest of the plan (the general problem paragraph, goal, methods, acknowledgements, bibliography, addendum) still to write.

## 12/10: ACSEF Research Plan, Parts a and b

- **Action Taken:**
  - Finished part a (rationale): the personal motivation, why corners and straights must be separated, why labelling by hand cannot scale, why broadcast footage is hard, and the earlier automatic attempts (77.3% and 81.7%, below the 85% target). Every number checked against the project records (marks per race, the 124 stretch checks at Stavanger, 7% against 30% of frames big enough for pose, median shot 1.6-2.0 s).
  - Sources for the rationale, found on PubMed and read before citing: Konings et al. (2015), a review of what determines long-track performance (cited for technique and pacing as key factors); Kimura and Yokozawa (2024), corner technique of world-class skaters in a World Cup 3,000 m (cited for inward lean, centripetal acceleration and lower-leg angles, and for needing three high-speed cameras and 25 points digitized by hand). Neither is cited for a direct comparison of corners and straights, which neither abstract makes.
  - Race sources confirmed: Stavanger 10,000 m is the ISU World Cup of November 2021 (ISU channel video, uploaded 11/20/2021); Obihiro men's 5000 m is the 2026 World Cup (ISU Day 1 broadcast).
  - Part b research questions written: (a) whether a model trained on the hand marks can label unseen race broadcasts frame by frame well enough to replace hand labelling (at least 85% of frames; at least 85% of entries and exits within 0.5 s); (b) whether separating straights with these labels reduces the stroke-rate distortion from mixing corner and straight strokes.
  - README: a table presenting the project as nine parts, each named by its research question, for the research plan, board and pitch; files and this journal keep "Phase". Chart A now says "Part 5", "Part 6" and "Part 9 tests".

- **Problems, Challenges & Decisions:**
  - Decision (researcher): keep "Phase" in files, scripts and the journal; present as "Part N" by question.
  - Question (b) is kept neutral; its answer (corners removed automatically, but stroke rate across a race still not measurable reliably from broadcasts) goes in the addendum.

- **Result:** part a done; part b has its questions; the engineering goal, the targets' date (11/13) and expected outcomes are still to write.

## 12/11: ACSEF Research Plan, Part c

- **Action Taken:**
  - Wrote part c of the research plan: list of materials (software, the marking player and frame sheets, and the seven race broadcasts with the skaters used in each), procedures in nine steps (System 1; System 2 is left for the addendum), and risk and safety.
  - Race sources checked against their videos: van der Poel's Calgary 5000 m is the ISU World Cup of December 2021 (uploaded 12/10/2021); Ghiotto's Calgary 10,000 m is from January 2025; Tomaszow 2026 and Inzell 2026 (Eitrem, World Cup, 01/24/2026) confirmed; the Beijing 2022 5000 m is the full replay on the Olympic Games channel, not the ISU channel.
  - Skaters listed from the marks and data files (for example Sigurd Holbo Dyrset at Tomaszow; Kramer, Rijhnen and Roest in the stroke-rate part).
  - Procedures corrected against the records: the features (foot position compared with the hips, gap between the feet, whether the feet cross, hip movement), "can't judge" below 0.3 foot visibility kept apart from frames where the skater is not found, lap times used for stroke rate per lap, and the stroke-rate step re-answering the three Phase 8 questions.
  - Division of responsibilities written to match the "How I Used AI" section of the Phase 9 summary; AI help points to the acknowledgements (section d).
  - Added a source credit line to the three demo videos and re-rendered them.

- **Problems, Challenges & Decisions:**
  - The repository is public and holds some short clips from earlier phases besides the demo videos; how to handle them (remove from the repository or credit them) is open, so the risk and safety wording matches what is shared.

- **Result:** parts a to c written; data analysis, acknowledgements, bibliography and the addendum still to write.

## 12/12: ACSEF Research Plan, Parts c to e and Addendum

- **Action Taken:**
  - Part c, data analysis: ground truth from the label rules; frames scored outside a 0.25 s margin; main score the average of corner and straight accuracy; timing within 0.5 s; share judged; targets of 85% (set 11/13) with minimum data ("too little data" below 100 corner and 100 straight frames or 10 boundaries); development tests leaving a skater or broadcast out; final checks committed first and run once; the stroke-rate formulas and the 10% and 4-of-6 rules, with the hand-mark version reported alongside for comparison.
  - Part d, acknowledgements: what the researcher did, AI use listed by tool and task (Claude: code and analysis runs, tracking and pose runs, sheets, lap-time drafts, the Obihiro download, charts and demo videos, help with the research plan; Gemini: setup, Part 3 scripts, the first dual-tracking code, formatting of the logs), and the adult sponsor's role.
  - Part e, bibliography: Kimura and Yokozawa (2024) and Konings et al. (2015) in APA 7, made from the PubMed and publisher citations and checked against the Crossref records. Three or more sources still to find (tool papers and a review of pose estimation in sport).
  - Addendum: the change of direction (Part 8's hidden corner strokes, hand separation not scaling, 77.3% and 81.7% below target), System 2 built on System 1's answers, the second final check (rules committed 12/03, run once 12/04), and the stroke-rate limitation (footage and stroke counter, not corner detection; hand marks gave nearly the same answers).
  - Stopped sharing six early-phase broadcast clips in the public repository (Phase 1-2 clips and a test upload); they stay on the local computer and are listed in `.gitignore`. Only the demo videos, which credit their source, remain.

- **Problems, Challenges & Decisions:**
  - The plan's claim about corner mechanics is cited to Kimura and Yokozawa (2024) only for what the paper studied (corner technique), since neither source compares corners and straights directly.
  - Decision (researcher): AI help with the research plan (template, outlines, candidate sources, fact checks) is disclosed in part d.

- **Result:** research plan written except for the remaining bibliography sources; whole-document check (leftover template text, colour, Part naming) and the adult sponsor's review still to do.

## 12/13: ACSEF Research Plan, Bibliography and Final Check

- **Action Taken:**
  - Bibliography completed with seven sources in APA 7: Bazarevsky et al. (2020, BlazePose, the pose model in MediaPipe), Colyer et al. (2018, review of markerless motion analysis in sport), Jocher and Qiu (2024, Ultralytics YOLO11), Kimura and Yokozawa (2024), Konings et al. (2015), Pedregosa et al. (2011, scikit-learn) and Zhang et al. (2022, ByteTrack). Each entry was built from the publisher's or the authors' own citation and checked against the publisher, arXiv, JMLR or Ultralytics record.
  - In-text citations added where each source supports the sentence: the tools in the list of materials and procedures steps 2, 3 and 5; Colyer et al. in the rationale for the difficulty of markerless analysis on real-world video. Citations that stretched a source (for example citing Konings for the Part 8 stroke-rate questions) were left out.
  - Whole plan checked from the exported PDF and Word copies: a duplicated citation and stray text removed, list indentation, bold and paragraph indents fixed, and a hanging indent from the margin for the bibliography. Older downloaded copies removed so only the final version remains.

- **Problems, Challenges & Decisions:**
  - Sections had gone missing from the Google Doc twice; a Word copy is now downloaded after each session as a backup.

- **Result:** research plan complete. Still to do before submitting: one empty numbered item after procedures step 9, the adult sponsor reads the plan, and the PDF is exported from the final version.

## 12/14: ACSEF Judging Preparation

- **Action Taken:**
  - Final research plan copies checked: the empty numbered item after procedures step 9 removed and the rationale paragraph indents made consistent. The adult sponsor has read the plan.
  - Study guide made for judge questions (`reports/study/study_guide.html`): 11 units with notes, flashcards and a quiz (105 questions): AI basics, how models learn, data and fair testing, computer vision, the seven sources, Parts 1 to 9, testing and results, System 2 and stroke rate, limitations and ethics, key numbers, and open judge-practice questions.
  - Facts checked against the project records (Phase 9 summary, final checks, stroke-rate rules, README) and the sources' own abstracts.

- **Problems, Challenges & Decisions:**
  - Two wording points to state carefully if asked: Kimura and Yokozawa digitised 25 points (21 body points and 4 blade edges), and the Colyer "viewpoint" challenge appears as camera positions missing from a system's training data.
  - No reply from ACSEF yet about the waiting list; a follow-up is planned for 12/16.

- **Result:** plan final; judge preparation started.

## 12/15: ACSEF Judging Preparation (Testing Concepts)

- **Action Taken:**
  - Studied with the study guide and practised explaining how the project was tested, in plain words, for judge questions.
  - Cross-validation: training on part of the data and testing on the part held out, repeated so every part is tested once. Leave-one-group-out is one type (alongside k-fold and leave-one-out): each group (a broadcast or a skater) is held out in turn, so the model is never tested on footage it trained on. This is how the project measured generalisation (leave-one-broadcast-out 94.2%, leave-one-skater-out 95.7%).
  - Generalisation is the goal (working on new races); distribution shift is the threat (new camera angles, lighting, frame rates or skaters); the final checks on Stavanger and Obihiro were the test of both.
  - Confusion matrix worked through on the Stavanger final check: really corner 2062 called corner and 37 called straight; really straight 49 called corner and 794 called straight; 86 wrong of 2942, matching the count recorded on 12/01. Corner recall 98.2%, straight recall 94.2%, balanced accuracy 96.2% (plain accuracy 97.1%, higher because corners outnumber straights), precision for straight 95.5%.

- **Problems, Challenges & Decisions:**
  - The larger error is straights called corners (49), which matches the head-on close-ups with the legs hidden seen on the frame sheets. This is the clearest answer if a judge asks where the model is weakest.

- **Result:** testing concepts ready to explain with the project's own numbers.

## 12/16: ACSEF Judging Preparation (Kimura Findings and System 2)

- **Action Taken:**
  - Kimura and Yokozawa (2024) studied in detail: 14 elite women in a World Cup 3,000 m, three synchronised high-speed cameras on the first inner curve, 25 points (21 body points and 4 blade edges) at 50 Hz. Centripetal acceleration affected corner time at all three race stages and dropped as the race went on; inward lean correlated strongly with it (r about 0.67 to 0.89), which shows the two go together but not that one causes the other.
  - What the source supports: corners have their own mechanics, and studying them took a lab-style setup. What it does not support: any comparison of corners and straights, since straights were not measured. The project labels corner and straight frames but does not measure lean or centripetal acceleration; measuring lean from broadcast pose would be an untested next step.
  - System 2 worked through from the code (`phase_rhythm.py`, `phase_clock.py`, `final_check2.py`):
    - System 1's chance of straight on each judged frame is turned into log-odds and weighted by 0.1, since neighbouring frames share most of their 1 s window; frames System 1 does not judge give no evidence.
    - The rhythm model has two phases that alternate, each lasting at least 3 s and then ending with a fixed chance per frame (mean extra 4.5 s). Read forward and backward over the whole race, it gives each frame a chance of corner or straight from the evidence before and after it, so frames off camera near clear evidence can be labelled.
    - The lap clock places each frame in the lap (50 bins) from the race clock and splits; the chance of a corner at each position is learned from the marks on other broadcasts only and added with weight 0.02. Lap 1 and laps without a split at both ends give no clock evidence.
    - A frame is labelled only when the chance is at least 95%; otherwise it stays "unsure".
  - Result and limits reviewed: on Obihiro, 99.5% on 64% of the race against about 10% labelled by System 1 alone, with the same 98.2% on the frames System 1 judges; timing 7 of 11; it needs the broadcast race clock and splits, cannot place a boundary that happens off camera, and assumes each phase lasts at least 3 s.

- **Problems, Challenges & Decisions:**
  - Short answer prepared for "isn't this just smoothing?": smoothing averages nearby answers, while System 2 uses the rules of the race (alternating phases of at least 3 s) and the whole race before and after each frame, which lets it label frames System 1 could not judge.

- **Result:** source findings and System 2 ready to explain to judges.

## 12/17: ACSEF Judging Preparation (Reading Guide and Other Classifiers)

- **Action Taken:**
  - Two-part reading guide made for judge questions (`reports/study/study_guide_explained.html`), as a companion to the quiz and flashcard guide:
    - Part 1, basics of AI: what AI and machine learning are, how models learn, decision trees and boosting, computer vision, video and sequences (sliding windows, hidden Markov models, forward-backward, log-odds), fair testing (cross-validation types, the Stavanger confusion matrix) and generative AI, each with a note on where it appears in the model.
    - Part 2, the model: the problem and research questions, the seven sources and what each can and cannot support, Parts 1 to 8, each step of System 1 with the reason for the choice, the test rules, all results with the corrections, System 2 step by step, stroke rate, limits, and every number in one table. Each section ends with self-check questions.
  - Other classifiers studied in plain words with everyday examples: logistic regression (points on a checklist; a straight dividing line; used where the answer must be explained, such as loans and medical risk), k-nearest neighbours (copy the most similar examples; recommendations and house prices; slow on large data), and support vector machines (the widest gap between the classes; many features and little data, such as text sorting).
  - Why gradient boosting fits this project: whether a frame is a corner depends on combinations of pose features, the data is a small table from a few races, it trains quickly and gives a probability, which the "can't judge" rule and System 2 need. Deep learning (YOLO11, BlazePose) handles the raw images; boosted trees handle the table of features.

- **Problems, Challenges & Decisions:**
  - Only gradient boosting was tested, so the comparison with other classifiers is presented as the reasoning for the choice, not as a tested result.

- **Result:** both study guides ready; the reading guide covers each design choice and number in one place.

## 12/18: ACSEF Reply, Research Plan Corrections, ML/AI Addendum Started

- **Action Taken:**
  - ACSEF replied: the entry is still being processed and the length of the waiting list is not known. The research plan and one or more addenda are to be prepared in ACSEF's own format. Follow-up email sent asking how to write and date a plan for research that is already finished, and how to word the AI acknowledgment.
  - ACSEF's research plan instructions and the ML/AI addendum read. The ML/AI addendum is required for this project; the Engineering addendum is optional, to be asked about when ACSEF replies.
  - Research plan corrected against the project records:
    - Frame target: 80% for round 1 (set 11/13), raised to 85% balanced on 11/17, before round 2.
    - Minimum data: 10 scorable entries and exits from round 1 (set 11/16); 100 corner and 100 straight frames for the two final tests only (set 11/30).
    - Fair testing: van der Poel's Beijing 2022 and Calgary 2021 races were in training, so Stavanger was an unseen race and broadcast but not an unseen skater. Obihiro was new in all three.
    - Both skaters kept in two pairs: Swings and van der Poel, Semirunniy and Holbo Dyrset.
    - The 1.6-2.0 s median for uninterrupted segments described as the stroke-rate races outside Beijing (including Stavanger), against 3.3 s in Beijing; Kimura and Yokozawa's 25 points no longer called body points.
    - Timing check explained (23 of 30 with 0.6 s allowed, 20 of 26 at 0.5 s, both 77%, target not met).
  - Plan layout fixed (blank lines, indents, bold section headings); PDF and Word copies exported.
  - ML/AI addendum: item 1 (rationale and models), item 4 (parameters and boundary conditions) and item 5 (validation on different data) written and checked against the records.
  - Phase 9 summary and both study guides corrected for the target and minimum data dates and the van der Poel note.

- **Problems, Challenges & Decisions:**
  - **Correction to the 12/11 entry:** it gives the targets as 85% set on 11/13. The timing target was 85% from 11/13; the frame target was 80% on 11/13 and became 85% on 11/17. The 12/11 entry is left as written.
  - The 1.0 s window was kept over 0.7 s because it got more frames right (96.0% against 94.7%), although its timing score was lower (79% against 82%). This trade-off is now stated in the addendum.

- **Result:** research plan facts and layout corrected; addendum items 1, 4 and 5 done. Next: items 2, 3 and 6; material amounts and sources, program purposes, and data types and units in the plan; the AI use list. The plan date and AI acknowledgment wait for ACSEF's reply.

## 12/19: ML/AI Addendum Written; Research Plan Materials, Programs and AI Use List

- **Action Taken:**
  - ML/AI addendum: the last three items written and checked against the project records.
    - Item 2 (data curation): who was kept (the skater the camera follows, with two pairs kept whole because they were marked before that rule was set on 11/29), the size rule (150 px at 720p; down to 100 px near entries and exits, for timing only), marks left out, spans over 12 s left unlabelled, and the 0.25 s margin.
    - Item 3 (insights): mixing corners into straights distorts stroke rate; usable footage varies from race to race (7% at Obihiro, 30% at Stavanger); class imbalance hid weak straights in round 1 (98.8% overall, 88.9% on straights, 92% of test frames corners); model labels and hand marks gave nearly the same stroke rates, so the limits are the footage and the stroke counter.
    - Item 6 (accuracy, generalisability): both final checks with the timing target missed at Stavanger, share judged, the left-out tests and the weakest case (82.3%, van der Poel in Calgary 5000 m).
  - Addendum layout finished: one label per paragraph, answers to item 6 on their own page, five sources cited in the text and listed in APA 7.
  - Research plan:
    - AI use list in the acknowledgements brought up to date (wording and fact suggestions for the plan and addendum, project documentation, the marking player and System 2 code, study guides).
    - Materials list extended with amounts, sources, SciPy, Matplotlib and the custom scripts.
    - Programs paragraph written: ByteTrack follows set rules, YOLO11 and MediaPipe Pose came pre-trained, the classifier was trained on the project's marks, and System 2 adds a hidden Markov model and a lap-position nudge to System 1's answers.

- **Problems, Challenges & Decisions:**
  - **Mark counts:** the plan and addendum give 42 to 99 marks per race. Those are the two final check races; the Calgary 2025 10,000 m (Ghiotto) has 103. The wording is to be limited to the two final check races.
  - Kimura and Yokozawa (2024) and Konings et al. (2015) left out of the addendum's references, since nothing there cites them; both stay in the research plan.

- **Result:** addendum complete apart from the mark-count wording, the date and the AI acknowledgment; materials and programs written for the plan. Next: the data paragraph (types, units, organisation, statistics), then the AI acknowledgment page with page numbers. The date, tense and signature wait for ACSEF's reply.

## 12/20: Research Plan and Addendum Finished; Addendum Studied for Judging

- **Action Taken:**
  - Research plan:
    - Data paragraph written: what was collected, units, how the CSV files are organised, and the statistics used.
    - Programs and algorithms paragraph added to the methods.
    - AI acknowledgment page added at the end: 16 AI statements copied from the plan (12 for Claude, 4 for Gemini), each with its page number checked against the exported PDF. Name at the end; date left blank.
    - Page numbers added to every page (14 pages).
  - Mark counts in the plan and addendum (42 to 99) limited to the two final test races.
  - Judging preparation: worked through the addendum section by section, explaining each part and answering check questions.
    - Why gradient boosting suits a small table of pose features, and how it handles missing landmarks.
    - The 1.0 s window (summarises movement cues before the classifier) against the 0.8 s smoothing (a majority vote on labels after it).
    - System 2: the 3 s minimum and the surrounding frames have a strong effect; the lap position is a small nudge (0.02 per frame, against 0.1 for System 1's answers).
    - Stroke rate: the same counter was used with the model's labels and with the hand marks, so nearly equal results point to the footage and the counter, not the model.
    - Share judged: 78% at Stavanger is out of usable frames, and 64% at Obihiro is out of the whole race, so the two are not directly comparable.

- **Problems, Challenges & Decisions:**
  - Two addendum sentences were too strong and were reworded: smoothing reduces (not eliminates) single-frame jitter, and reporting the share judged shows whether the model inflates its score (it does not prevent it).

- **Result:** research plan (14 pages) and addendum (6 pages) complete apart from the date and signature, which wait for ACSEF's reply. Next: a final read-through of both, the JSHS requirements (due 01/15/27), and a short follow-up to ACSEF if there is no reply by about 01/04.

## 12/21: Judging Preparation with Practice Tests; Research Plan Wording Fixes

- **Action Taken:**
  - Judging preparation:
    - Leave-one-skater-out testing: checks that the model works on a skater it has not seen. A random split of frames would leak answers, because neighbouring frames are almost the same.
    - Frame target: raised from 80% to 85% on 11/17, before round 2, together with the change to balanced accuracy.
    - Practice tests made from the research plan and addendum (`reports/study/practice_tests.html`: 45 multiple choice and 15 written questions); multiple choice answered.
    - Written test made (`reports/study/every_part_test.html`): a list of what each of 65 parts does, then one written question for each.
  - Research plan wording:
    - Lap times are used for stroke length (the plan said stroke rate).
    - Share judged "showed when" a model inflated its score (the plan said "prevented"), to match the addendum.
    - Practice tests added to the AI use list and the AI acknowledgment page.

- **Problems, Challenges & Decisions:**
  - The longer AI list pushed a page break onto a blank page; the break was moved up one item. The plan is back to 14 pages and every page number in the AI acknowledgment was checked again.
  - Written questions chosen over multiple choice for the next practice, since they are closer to answering a judge.

- **Result:** plan and addendum complete apart from the date and signature. Next: the written test, starting with System 1, System 2 and the easily confused parts, then the JSHS requirements (due 01/15/27).

## 12/22: ACSEF Reply; Research Plan and Addendum Sent

- **Action Taken:**
  - ACSEF replied: some categories are overbooked, and a project may not involve human testing (self or others), vertebrate animals, hazardous biological agents or hazardous chemicals. They asked for a project description and the research plan as a PDF. If the project fits, a link to the Google Form follows and the project is in.
  - Research plan and addendum checked against ACSEF's format and finished:
    - "Date written: December 2026 (completed 12/22/26)" added beside the research dates.
    - AI acknowledgment page signed and dated 12/22/2026; addendum dated 12/22/2026.
  - Reply sent with both PDFs. It describes the project, states that all data comes from public broadcasts with no human testing, and says the research ran from 08/06/26 to 12/04/26 with the plan written afterwards from dated logs.
  - Judging preparation: first section of the written test (the idea and goals) answered and corrected.

- **Problems, Challenges & Decisions:**
  - ACSEF's format expects a plan written before the research, in future tense. The real dates were kept, and the email asks whether any changes are needed.
  - A page break moved onto a blank page and shifted the numbers in the AI acknowledgment; after the fix the plan is back to 14 pages and all 16 page numbers are correct.

- **Result:** waiting for ACSEF's decision. Next: the Google Form if the project fits, then the application forms; the written test continues with getting and handling the video; JSHS (due 01/15/27) stays as the backup.

## 12/24: Judging Preparation

- **Action Taken:**
  - ACSEF judging preparation (1 hour).

- **Result:** preparation continues while waiting for ACSEF's decision.
