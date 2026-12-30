# Frameletter

A local Windows browser app for extracting burned-in English, Burmese, Simplified Chinese and Traditional Chinese subtitles. Open **Launch.cmd** on the configured laptop and keep its terminal open. Bookmark [Frameletter](http://127.0.0.1:51535) to return to the same local address. Opening the launcher again reuses the running app.

After an OCR or page update, press **Ctrl+R**. A refresh leaves running extractions and Gemini reviews alone. Pending OCR changes load on the next idle refresh or when starting the next job. Choose **Extract again** to apply a new reader to an existing video. Your previous result stays in Library. If you close the server or restart Windows, start **Launch.cmd** again. Changes to the launcher itself or installed dependencies also require a restart.

## Burmese subtitles

Choose **Burmese** and **Local OCR · Kraken**. The recommended settings are **4 FPS**, **Auto** workers (one worker using four CPU threads) and **Subtitle change detection** on. Existing manual settings still apply. **BurVision-Lite** and **Tesseract** are available in the same menu. Paused jobs resume with their saved reader. Select **Extract again** to create a separate result.

Kraken and BurVision-Lite work best on centered, light lettering with dark outlines. The Burmese bottom preset reaches the lower edge to include low vowel marks. For the most reliable results, draw a custom region around both lines with a small margin. Keep other languages, watermarks and credits outside the box. Frameletter groups letters and marks by row and filters out thin, square lettering from a second subtitle track. It reads the middle frame of each stable caption. Kraken checks uncertain marks using alternate stroke thicknesses and spacing. Two alternate readings must agree before they can replace the first. Weak characters, uncertain rows and unresolved disagreements lower the confidence score. It checks long holds again every eight seconds. For small plain text on a uniform dark panel, both readers can fall back to Tesseract. Choose Tesseract directly for other styles that the outline detector misses.

Keep the four files in `models/burmese` together when moving Frameletter. Setup checks their integrity. If Kraken is unavailable, new Burmese jobs default to Tesseract.

### Burmese model credits

Frameletter packages these third-party models for local inference as ONNX files with separate alphabets. Each model retains its own license.

- [Burmese Kraken OCR](https://huggingface.co/pndaza/burmese-kraken-ocr) by pndaza is provided under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The converted model and character mapping are `kraken.onnx` and `kraken.json`.
- [BurVision-Lite PP-OCRv6 v0.1](https://huggingface.co/htoomyattun/BurVision-Lite-PPOCRv6-v0.1) by Htoo Myat Tun (htoomyattun) is provided under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The ONNX model and alphabet are `burvision.onnx` and `burvision.txt`. This model is for noncommercial use and adaptations of it must carry the same license.

## Video shortcuts

In **Subtitle review**, playback highlights the current line and scrolls the subtitle list to keep it in view. Pausing keeps the current line highlighted. The highlight clears between captions. Search limits tracking to matching lines, and multi-select keeps the list still while you choose lines.

Press **?** or click the keyboard icon below the video to see all shortcuts. **K** or **Space** toggles playback. If a button has focus, Space activates that button. Shortcuts are inactive while you type or edit.

Use **← / →** to skip 5 seconds, **Shift + ← / →** to skip 1 second, or **J / L** to skip 10 seconds. Skipping keeps the video playing or paused. In Subtitle review, **[ / ]** pauses on the previous or next subtitle in the current list, including filtered results.

Use **M** to mute or unmute, **↑ / ↓** for volume, and **F** for full screen.

## On a new laptop

Install 64-bit Python 3.13 with tkinter and FFmpeg with ffprobe on PATH. Run `powershell -ExecutionPolicy Bypass -File setup.ps1` from this directory. Setup installs the Python dependencies in a project environment and verifies SHA-256 checksums for PP-OCRv4 English, both PP-OCRv6 models and the four Tesseract language models.

## Local OCR performance

On first launch, Frameletter tests English and Chinese separately. It also runs any missing tests after an upgrade. Simplified and Traditional Chinese share one PaddleOCR model and one recommendation. Both scripts appear in the Chinese sample set. The tests use local sample captions, with no access to your videos or cloud requests.

In **Settings**, select **All models** or one model, then click **Run performance test**. Close Settings if you like. Auto saves separate device and worker recommendations for English v6 Small, English v4 and Chinese v6 Medium. Retesting one model keeps the other results. Wait for the test to finish before starting extraction or review.

**Max OCR batch size** defaults to 8. Choose any limit from 1 to 8 in **Settings → Local extraction**. Each worker reads up to that many English or Chinese PaddleOCR line images together when they have the same model input width. Smaller limits reduce peak memory use. Choose 1 to read images individually. The extractor reads frames ahead within a memory budget and keeps subtitles in timestamp order. Tesseract-only readers and the separate AI review request size are unaffected.

Choose a batch size, click **Run performance test**, then **Save settings** to use that size for new or resumed extractions. Auto stores test results separately for each language and batch size. Returning to a tested size restores its results. Untested sizes default to one CPU worker in Auto until tested. Starting the app runs missing tests for the saved size.

**Compare test results** shows estimated captions per second for a workload of 1,000 captions. Each measurement includes worker startup and uses the extraction queue at 4 FPS. The English test processes 384 captions with varying widths, dark panels and a possible letter ambiguity. The Chinese test processes 192 captions. Frameletter tests CPU and compatible DirectML GPU processing with up to six workers, subject to available memory and CPU capacity. On multi-GPU PCs it tries the hardware adapter with the most dedicated memory. Real video speed varies with decoding, text size, background motion and how often subtitles change.

**Processing device** and **OCR workers** default to Auto. Each new or resumed local extraction uses the recommendation for its subtitle language. You can override either choice, including selecting **GPU** and **6 workers**. Save settings to keep manual changes. A new test updates Auto and preserves manual choices. If GPU processing fails, Frameletter continues on CPU from the last saved section. All Burmese readers and Tesseract run on the CPU. GPU acceleration covers English and Chinese PaddleOCR recognition. Video decoding, masks and voting still use CPU. The Gemini extraction modes retain their existing sequential request handling.

**Subtitle change detection** is on by default for English local OCR. Frameletter compares bright strokes and reads a clear image from each half of a stable sequence. If both readings agree with high confidence, it reuses that text. Otherwise it checks the remaining images. Turn the option off to inspect subtle changes more closely. Chinese PaddleOCR uses its own stroke comparison and gap recovery. Local extraction decodes continuously, prepares a bounded set of upcoming frames, assembles readings in timestamp order and runs noise cleanup at completion.

Setup installs the optional GPU runtime in a separate project folder. If it is unavailable, CPU extraction remains available. Rerun setup after installing GPU support, then run the performance test again.

## Extract and review

1. Open a video and select its subtitle language. Click **Auto-detect** to draw a box around the subtitles, or draw one yourself. Include both lines if they wrap. Drag a corner to resize both dimensions, a side handle to adjust one edge, or inside the box to move it. Drag outside the box or hold Shift and drag anywhere to redraw. Press Escape during a drag to cancel. The region menu also offers presets and numeric coordinates.
2. Start extraction. Frameletter checks four frames per second by default. Choose **Settings → Extraction frame rate → 8 FPS** for brief subtitles or finer timing, then **Save settings**. The rate applies to new extractions, including **Extract again**. Paused jobs resume at their original rate. Library shows the rate used for each run.
3. Pause to edit or stop. Progress and the open subtitle are saved together every 12 seconds of video. Resume from Library after a restart.
4. Click a subtitle timestamp to inspect its frame, then edit the text and times. Search or add missing lines. Export SRT for playback or TXT for reading. Video playback depends on browser codec support. Frame seeking uses FFmpeg and also works with MKV.

### Skip the intro and end credits

In **Setup**, seek to the first frame you want and click **Use current time** under **Start OCR at**. Seek to the first frame of the credits and click **Use current time** under **Stop OCR at**. You can also type times such as `07:35`, `01:42:30` or `01:42:30.250`. Leave either field blank to use the beginning or end of the video. **Full video** clears both fields.

OCR starts at the start time and stops before the stop time. Progress measures the selected section. Subtitle timestamps stay aligned with the original video, and the entire video remains playable. Each extraction saves its own range. Changing either time on a paused or completed extraction starts a separate run and keeps the earlier version in Library.

### Automatically find subtitles

**Setup → Auto-detect** samples up to 20 frames between the selected OCR start and stop times. This runs locally with no API calls. A scan starts only when you click the button. Opening a video restores the applicable saved box or preset. After changing the language or time range, click **Auto-detect** again to update the box.

Frameletter looks for rows of changing text in consistent positions. Local OCR checks the selected writing system. The detector tries to include wrapped dialogue and exclude logos, Pinyin and other languages. It uses one fixed box for the extraction. The sample count shows where the row was found, not a measure of OCR accuracy.

Use **Next sample** to inspect other frames. **Undo** restores the previous selection and position. The suggested box is saved for this video, separate from the last hand-drawn box. You can resize or move it before extracting. If there is too little changing text, the previous box stays in place. For moving captions or different layouts, select a time range and check the box manually.

### Reuse a custom region

When you draw, move or resize a custom region, Frameletter remembers its position and size as percentages in this browser. New videos use the same box while **Custom region** is selected. Choose a preset to stop applying the custom box, then choose **Custom region** again to recall it. **Reset region** restores the original selection for the current run. Saved extractions retain their own regions for playback and review.

### Automatic OCR cleanup

When extraction finishes, Frameletter filters likely OCR noise locally before showing the final subtitles. It checks readings lasting up to 250 ms with a score below 80. It looks for rapidly changing fragments or especially weak readings with obvious clutter. A low score alone does not remove a line. Manual edits and pending review suggestions are protected.

The subtitle list shows how many lines were removed. Choose **Undo** to bring them all back, including their original timing. If you also deleted lines manually, Undo restores the last manual deletion first. Cleanup applies to new and resumed extractions. Previously completed versions stay unchanged.

### Delete and restore subtitle lines

**Delete** removes a line immediately, including from the edit window. For multiple lines, choose **Select** in Subtitle review, check the lines, then choose **Delete selected**. Shift-click to select a range. **Select all** includes lines further down the list. With a search active, **All matches** selects the matching lines only. Changing the search clears the selection. Lines awaiting an AI decision stay protected.

Use **Undo** or **Ctrl+Z** outside text fields to restore the last deletion, including an entire batch. Each saved version remembers one deletion even after a refresh or restart. The next deletion in that version replaces it.

### Reopen a moved or renamed video

Choose **Open video** and select the file in its current folder. Frameletter reads the file locally to match its contents against saved versions. Large files can take longer to open. Select a version if there are several.

- **Load saved subtitles** opens Subtitle review with the saved text, edits and timing. A paused Gemini review stays paused until you resume it.
- **Extract again** opens Setup for a separate run. You can adjust the settings before starting. Earlier versions remain in Library.

Older runs may have no stored fingerprint. If the original is missing, Frameletter checks file size, modification time, duration and resolution. Only tick **This is the same video** if you recognize it. Loading the confirmed match reconnects the original run and its review copies and saves a fingerprint for future moves. An edited or re-encoded video generally needs a new extraction.

## Local recognition

For English, select **Local OCR · PP-OCRv6 Small** (default) or **Local OCR · PP-OCRv4 English** under **Recognition engine**. To compare them, open a completed video, switch models in **Setup** and choose **Extract again**. Both versions stay in Library. Paused extractions resume with their original model. Both English models use batching, frame prefetching, optional change detection and selective Tesseract checks. The v4 reader retains its original line cropping. Both Simplified and Traditional Chinese use **PP-OCRv6 Medium** by default.

For both languages, center the subtitle region on the captions. Include the full width of the longest line and leave a small margin above and below it. Faint or unoutlined text can be missed.

English OCR detects bright outlined text and dark caption panels. It reads single lines from the original grayscale image and separates stacked captions. It checks possible capital I and lowercase l mix-ups with Tesseract and accepts a correction only when the rest of the text agrees. If the English neural model is unavailable, the CPU reader can still use Tesseract on its own.

For outlined English subtitles, v6 Small checks the shape of isolated digits and parentheses that may come from reflections. When it detects a separate Chinese row next to English dialogue, it excludes that row and rechecks suspicious word spacing on the isolated English text. Local English OCR also compares neighboring frames when a single accent changes in an otherwise stable caption. The most consistent spelling wins, including accented names.

English local OCR automatically checks the shape of apostrophes, double quotes and trailing dashes in frames already decoded for extraction. It can also recover a missing em dash at the end of a centered subtitle. A change requires a majority of sampled frames with at least two agreeing. Small or unclear marks may stay unchanged. This check uses no AI review requests. Choose **Extract again** to apply it to a previously saved video in a new run.

Chinese OCR separates smaller pinyin rows and extends the crop to include faint strokes at the edges. It reads the original grayscale image first and retries weak readings using isolated strokes. It checks for separated strokes in 一、二、三 and six visible dots in a Chinese ellipsis. Simplified Chinese mode uses Windows language tables to normalize Traditional variants. Traditional Chinese mode keeps the recognized characters as written.

When Chinese PaddleOCR finds no text, it also checks for a stable line of bright outlined strokes across half a second of samples. It retries the whole line and can read isolated characters together before restoring visible six-dot ellipses. The extra check runs locally during extraction. For an older result, choose **Extract again** with Chinese PaddleOCR to scan gaps in a new copy. AI review of Chinese subtitles only checks existing lines.

**Local OCR · Tesseract** keeps the earlier pipeline available for comparison or for dark and low-contrast captions. It is the fallback if the Chinese ONNX reader is unavailable. Library identifies the reader used for each local Chinese run. You can run **AI review** after either local reader.

## AI subtitle review

After extraction, open **Subtitle review → AI review**. Choose **Gemini API**, **Local Codex** or **Antigravity (AGY)**. Pick **Smart review** for English and Chinese, **Low-confidence lines** for unreviewed lines with an OCR score below 80 or **All lines** for the entire transcript, including manual edits. Search filters do not limit the selection.

**Smart review** checks suspicious text, timing, repeated fragments and disagreements between local OCR readings. It can send possible missing captions to the reviewer too. Clear **Check gaps for missing subtitles** to skip sending those crops. Suggestions stay in a separate Library copy until you approve them. No AI requests are made by Smart review during local extraction.

In **Settings → Smart review**, configure English and Chinese independently. Simplified and Traditional Chinese share settings.

| Option | English | Chinese | Effect |
|---|---|---|---|
| Parallel analysis | On | On | Cross-check frames during local extraction. This can slow extraction and save time later. |
| Selective cross-checking | Off | On | Limit secondary OCR to suspicious lines and possible gaps. Subtle errors can slip through. |
| Combined AI requests | Off | On | Fill an incomplete line batch with gap crops. This can delay the final request until the scan finishes. |

New local extractions can cache the selected lines. If the dialog shows **Auto**, local analysis runs when you start the review. This also works with older videos, edited subtitles and changed cross-checking preferences. Run setup again if an older installation lacks the additional OCR models. For highest coverage use **All lines**.

For English, selecting **All lines** with Codex or AGY enables **Check gaps for missing subtitles** by default. While the selected CLI reviews saved lines, Frameletter scans uncovered time within the extraction range at 30 FPS, using the saved subtitle region. It looks for stable groups of bright letters for about 0.13 seconds or longer. Single characters, moving captions, dark text and captions already covered by another line can be missed.

For **All lines**, the local scan sends one crop per candidate to the selected CLI in additional batches. The initial estimate covers saved lines only. No candidates means no extra requests. Clear the checkbox to skip this step. Gemini API supports gap checks in Smart review. Low-confidence reviews only check saved lines. Existing completed reviews stay unchanged.

Each confirmed gap appears as **Add line**. Choose **Approve** to include it in exports or **Skip addition** to dismiss it. Pausing saves completed batches and periodic scan checkpoints.

### Local Codex

Install the [Codex CLI](https://developers.openai.com/codex/cli/) on the Windows account running Frameletter. Sign in with ChatGPT using `codex login`. In **Settings**, choose **Local Codex** and click **Check login**. This checks the installation and account without sending images. Choose an image-capable Codex model available on your account. The default is GPT-6.1 Terra with Low reasoning. Choose **Custom model ID** to enter a different image-capable Codex model. Save to make Codex the default reviewer, or select it just for one review in the review dialog.

The CLI runs on this computer and sends the numbered subtitle crops to OpenAI using your ChatGPT plan. Internet access is required and plan limits apply. Frameletter runs each batch in an isolated temporary directory with tool access restricted and removes temporary crops afterward. This integration requires ChatGPT sign-in, skips API-key login and never falls back to Gemini. If Codex rejects the model with zero lines checked, change the Codex model in **Settings**, save, then choose **Resume review**. Once a batch succeeds, the review keeps that model. The Gemini modes under extraction setup still use Gemini.

### Antigravity (AGY)

Install and sign in to the Antigravity CLI on the Windows account running Frameletter. Choose **Antigravity (AGY)** in **Settings → AI review** and use **Check login**. The default is Gemini Hydrogen with Low reasoning. AGY sends cropped images to Google using your Antigravity account and counts toward its limits. The separate Gemini API key is only for Gemini API reviews and Gemini extraction modes.

### Customizing reviews

In **Settings → AI review**, select a reviewer and edit its settings. Saving remembers both CLI profiles and makes the selected reviewer the default. New installations start with AGY. Upgrades keep the existing provider and update the previous Codex preset to Terra. **Restore defaults** resets only the displayed CLI profile. Click **Save settings** to apply it. You can also choose another provider for a single review.

Codex and AGY each default to 30 subtitle crops per request, four parallel requests, Low reasoning and one numbered image per batch. The models available depend on your account. You can choose 1–40 crops and 1–4 simultaneous requests. For large regions, the combined image may be scaled down. Select fewer crops or turn off **Combine crops** if small text is hard to read. Under **Image preparation**, adjust crop workers (1–4, default 4) or turn off prefetching to reduce memory usage.

The review dialog estimates requests using the selected provider’s batch size. For 388 selected lines, either CLI defaults to 13 requests plus any gap checks and retries. The Gemini API uses 1–30 images per request and defaults to 10. Google may charge for Gemini API requests, including retries.

Frameletter reuses CLI processes with a fresh conversation per batch. Completed batches keep their original timestamps even when responses arrive out of order. After the first successful batch, resuming keeps the original reviewer, model and reasoning level. Other performance settings can change on resume. Gap confirmations run in timeline order.

The review appears as a separate copy in Library. Pause and resume from Subtitle review. Resume skips completed batches. The original extraction remains available throughout.

After the final batch, Frameletter checks for duplicates locally, including across batch boundaries. It compares adjacent readings and checks video frames for near matches. A proposed merge shows the original lines together and spans their combined time. Separate appearances after a gap stay separate. This step makes no Gemini requests.

### Approve suggestions

When the task finishes, **Subtitle review** shows pending changes beside the video. Click a timestamp to inspect the frame. Choose **Approve** to apply that suggestion, or **Keep original** to dismiss it. Removals and merges require their own approval. Switch to **All subtitles** to see the current transcript. Use **Compare** on a pending line to return to its suggestion. Finish a line's decision before editing it manually.

Pending suggestions survive refresh and restart. SRT and TXT exports use the current transcript, excluding unapproved changes. The Library copy keeps your decisions separately from the original. Reviews completed before this update keep their previous results.

For Simplified and Traditional Chinese, Codex, AGY and Gemini API use Chinese punctuation in dialogue, including paired quotes such as `她说：“好！”` and six-dot ellipses `……`. They are instructed to preserve embedded English, URLs, codes, and numbers such as `3.50` and `10:30`. Frameletter also checks suggested punctuation locally. It ignores changes that only switch punctuation width or adjust extra spacing around Chinese characters. A suggestion to replace `“好”` with `"好"` disappears, while fixing a mismatched closing quote still requires approval. This check also covers pending individual corrections from earlier reviews. Your saved subtitle text and exports change only when you approve a suggestion.

Settings accepts a Gemini API key and model ID. The saved key uses Windows account encryption. You may use the `GEMINI_API_KEY` environment variable instead. Local OCR requires no key. In assisted mode, uncertain nonempty OCR readings are sent for review. Gemini-first sends changed crops until the job's request cap is reached. Both modes keep the local reading until you approve a suggested change. Gemini-only lines require approval to add. Google may bill requests according to the model and API tier.

### Retries and request counts

Each CLI reviewer counts one request per batch attempt. Temporary connection and malformed response errors retry up to four times. Sign-in, model access and account limits pause the review. Check login does not consume an image review request.

For Gemini extraction and review, the app retries temporary rate limits, server failures, connection timeouts and invalid responses up to four times. It waits 5, 15, 30 and 60 seconds unless Google specifies a retry delay. The countdown shows the next attempt. Pause cancels a pending wait. Access errors, reported daily quota exhaustion and exhausted retries pause the job. Resume after resolving the issue.

The API request counter includes every attempt for the current job. The retry counter shows how many of those were automatic retries. Both persist across pauses. Extraction requests, including retries, respect the configured cap. At that cap, extraction continues with local OCR.

## Storage and timing

The source video stays in place. The project keeps recognition models, the local SQLite library, saved edits, progress and encrypted settings under the ignored `.runtime` directory. The app processes one extraction at a time. The 12-second checkpoints bound repeated work after interruption. Runtime depends on video resolution, background motion, region size and hardware. Frameletter estimates subtitle boundaries in 250 ms increments at 4 FPS and 125 ms at 8 FPS.

## Adding a local OCR reader

Register a `ReaderSpec` in `ocr_readers.py` for each supported language and model combination. The model ID is saved with the extraction, so keep it stable for resumed jobs. The factory must be importable by a spawned Windows worker. It opens the model once per process and returns a function that accepts a grayscale frame and returns `(text, score, mask)`. Use a 0–100 confidence score and a frame-sized ink mask or `None`. Return `("", 0, None)` for a blank frame.

The same queue handles continuous decoding, bounded prefetch, parallel reads, ordering and checkpoints. Caption grouping and cleanup run after recognition. Readers can opt into additional features independently.

- Set `detect_changes` for shared bright-text segment voting. A custom `Timeline` can instead prepare regions, skip blank frames, reuse readings and recover gaps within a checkpoint. Chinese uses this path.
- A reader can supply `groups(frames, detect, fps, job)` to group stable samples before inference. Yield a list of timestamps and one worker input per group, or `None` for blanks. The pipeline replays the result at each timestamp. Burmese uses this path.
- For batching, call `ocr_batch.read_strip` with a model that implements `prepare` and `infer`. The key from `prepare` describes compatible inputs. Paddle uses padded width. Other models can choose a different key. Each batch must return exactly one result per input in order.
- Enable `gpu` only for a factory that can use the selected device. Register a separate performance profile and representative samples in `performance.py` when adding calibration. Without a profile, Auto uses one CPU worker until configured.
- Choose a default through `DEFAULTS` or expose a separate user selection. Language-specific rules such as punctuation recovery still need suitable frames and confidence scores.

Run `verify.py ReaderIntegrationTest` for the independent reader example and `verify.py` for the full regression suite.

## License

Frameletter's original source code is licensed under the [GNU General Public License, version 3 only](LICENSE) (`GPL-3.0-only`).

Third-party dependencies and models retain their own licenses. See [Burmese model credits](#burmese-model-credits) for the terms of Kraken and BurVision-Lite, including BurVision-Lite's noncommercial use restriction.



