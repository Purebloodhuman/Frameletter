"""Exercise recognition, checkpoints and exports using generated burned-in videos."""

import io
import json
import os
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

from PIL import Image, ImageDraw, ImageFont
import app as studio
import codex_review
import engine
import english_gaps
import english_punctuation as punctuation
import cleanup
import burmese
import chinese
import gemini_retry
import local_server
import performance
import ocr_batch
import ocr_readers as readers
import pipeline
from werkzeug.test import Client


class SampleReader:
    """A non-Paddle reader with two input types, no ONNX or Tesseract session."""

    def __init__(self, spec, lang, adapter):
        self.label = spec.label

    def prepare(self, frame):
        code = int(frame[0, 0])
        return ("light" if code > 127 else "dark", frame.shape[0]), code

    def infer(self, key, inputs):
        shade, height = key
        return [(f"{self.label} {shade} {height} {n}", 91, None) for n in inputs]

    def __call__(self, frame):
        return ocr_batch.read_strip(self, frame)


class ReaderIntegrationTest(unittest.TestCase):
    def test_burmese_grouping_and_stroke_filter(self):
        np = engine.np
        thin = np.zeros((30, 64), np.uint8)
        thin[5:25, 9:12] = 225
        self.assertTrue(np.array_equal(burmese.adaptive_ink(thin), thin))
        thick = thin.copy()
        thick[5:25, 9:18] = 225
        self.assertLess(np.count_nonzero(burmese.adaptive_ink(thick)), np.count_nonzero(thick))

        job = dict(width=640, height=180, region="[0,0,1,1]")
        mask = np.ones((2, 74, 64), np.uint8)
        frames = [(i * 250, i) for i in range(5)]
        def isolated(i, scale):
            return ((i,), mask) if i != 3 else ((), None)
        with patch.object(burmese, "isolate", side_effect=isolated):
            self.assertEqual(list(burmese.groups(frames, True, 4, job)),
                             [([0, 250, 500], (1,)), ([750], None), ([1000], (4,))])
            self.assertEqual(len(list(burmese.groups(frames, False, 4, job))), 5)

    def test_burmese_separate_rows_and_ignore_thin_square_track(self):
        np, cv2 = engine.np, burmese.cv2
        frame = np.zeros((160, 300), np.uint8)
        for x in (90, 130, 170, 210):
            for y in (47, 109):
                cv2.circle(frame, (x, y), 14, 225, 6)
        lines, _ = burmese.isolate(frame, 1)
        self.assertEqual(len(lines), 2)
        self.assertTrue(all(len(row) == burmese.LINE - 6 for row in lines))
        frame[80:] = 0
        for x in (90, 130, 170, 210):
            cv2.rectangle(frame, (x - 16, 93), (x + 16, 125), 225, 2)
        self.assertEqual(len(list(burmese.outlined_rows(frame))), 1)
        frame[:80] = 0
        self.assertFalse(list(burmese.outlined_rows(frame)))

    def test_burmese_mark_votes_and_confidence(self):
        reader = burmese.Reader.__new__(burmese.Reader)
        reader.burvision = False
        crop = engine.np.full((68, 128), 225, engine.np.uint8)
        base = ("ရွီ", .97, .85)
        improved = ("ရွှီ", .98, .88)
        with patch.object(burmese, "stroke_radius", return_value=3.0):
            reader.recognize = Mock(side_effect=[base, improved, improved])
            self.assertEqual(reader.line(crop)[0], improved[0])
            reader.recognize = Mock(side_effect=[base, improved, ("ရွေ", .96, .85)])
            text, score = reader.line(crop)
            self.assertEqual(text, base[0])
            self.assertLess(score, .80)
            reader.recognize = Mock(return_value=("မိုး", .96, .20))
            self.assertLess(reader.line(crop)[1], .80)
            with patch.object(reader, "line", side_effect=[("above", .99), ("below", .73)]):
                self.assertEqual(reader((crop, crop)), ("above\nbelow", 73, None))

    def test_burmese_short_second_line_is_a_change(self):
        mask = engine.np.ones((32, 100), engine.np.uint8)
        job = dict(width=640, height=180, region="[0,0,1,1]")
        frames = [(0, 0), (250, 1), (500, 2)]
        with patch.object(burmese, "isolate", side_effect=[
            ((0,), mask), ((1, 2), mask), ((1, 2), mask)
        ]):
            self.assertEqual(list(burmese.groups(frames, True, 4, job)),
                             [([0], (0,)), ([250, 500], (1, 2))])

    def test_burmese_packaged_readers(self):
        self.assertEqual(readers.default_model("mya"), "kraken")
        self.assertEqual(readers.resolve("mya", None).model, "tesseract")
        for model in ("kraken", "burvision"):
            spec = readers.resolve("mya", model)
            self.assertTrue(spec.available())
            self.assertFalse(spec.gpu or spec.batching)
            reader = spec.factory(spec, "mya", None)
            crop = engine.np.zeros((68, 128), engine.np.uint8)
            text, score, _ = reader((crop,))
            self.assertTrue(0 <= score <= 100)
            with patch.object(reader, "line", side_effect=[("first", .93), ("last", .87)]):
                self.assertEqual(reader((crop, crop)), ("first\nlast", 90, None))
        with patch.object(readers.ReaderSpec, "available", return_value=False):
            self.assertEqual(readers.default_model("mya"), "tesseract")

    def test_capabilities_are_independent(self):
        for lang in engine.LANGUAGES:
            classic = readers.resolve(lang, "tesseract")
            self.assertFalse(classic.gpu or classic.batching)
            self.assertEqual(classic.detect_changes, lang == "eng")
        with self.assertRaises(ValueError):
            readers.resolve("mya", engine.ENGLISH_V6)
        with patch.object(engine, "installed_english_model", return_value=None):
            self.assertEqual(readers.default_model("eng"), "tesseract")

    def test_independent_model_keys_and_incomplete_results(self):
        def sample(label):
            model = SampleReader(Mock(label=label), "eng", None)
            model.infer = Mock(wraps=model.infer)
            return model

        left, right = sample("left"), sample("right")
        dark = engine.np.zeros((13, 12), "uint8")
        light = 255 - dark
        tasks = [(left, dark), (right, dark), (left, light), (left, dark)]
        results = ocr_batch.read_block(lambda model, frame: model(frame), tasks, 4)
        self.assertEqual([r[0] for r in results],
                         ["left dark 13 0", "right dark 13 0", "left light 13 255", "left dark 13 0"])
        self.assertEqual(left.infer.call_count, 2)
        self.assertEqual(right.infer.call_count, 1)
        left.infer.assert_any_call(("dark", 13), [0, 0])
        left.infer.return_value = []
        for limit in (1, 4):
            with self.assertRaises(RuntimeError):
                ocr_batch.read_block(left, [(dark,), (dark,)], limit)

    def test_new_reader_uses_spawned_workers_and_checkpoint_queue(self):
        spec = readers.ReaderSpec("sample", "Test", ("eng",), SampleReader, batching=True)
        job = dict(lang="eng", model=spec.model, width=80, height=30, fps=4,
                   region="[0,0,1,1]", pos=123, duration=13123)
        frames = [(123 + i*250, engine.np.full((30,80), (i // 2 * 31) % 256, "uint8"))
                  for i in range(52)]
        observed = []
        with patch.dict(readers.READERS, {("eng", spec.model): spec}), \
             patch.object(engine, "frames", return_value=(f for f in frames)):
            chunks = pipeline.local_chunks(job, None, 2, True, threading.Event(), 3,
                                            lambda ms, f: observed.append(ms))
            results = [(start, list(rows)) for start, rows in chunks]
        self.assertEqual([(start, len(rows)) for start, rows in results], [(123,48),(12123,4)])
        self.assertEqual(observed, [ms for ms, _ in frames])
        expected = SampleReader(spec, "eng", None)
        self.assertEqual([(ms, row[:3]) for _, rows in results for ms,row in rows],
                         [(ms, expected(frame)) for ms,frame in frames])
        for (_, row), (_, frame) in zip([r for _, rows in results for r in rows], frames):
            self.assertIs(row[3], frame)

    def test_prepared_nonbatch_reader_blank_and_reuse(self):
        from concurrent.futures import ThreadPoolExecutor
        coordinator = Mock()
        coordinator.prepare.side_effect = [(1,), readers.REUSE, None, readers.REUSE, (2,)]
        frames = [(i*250, i) for i in range(5)]
        with ThreadPoolExecutor(2) as pool, patch.object(
            performance, "read_frame", side_effect=lambda frame, n: (str(n), 96, None)
        ) as read:
            rows = list(pipeline.prefetched(frames, pool, coordinator, 2, 200, False, None))
        self.assertEqual(read.call_count, 2)
        self.assertEqual([r[-1][0] for r in rows], ["1", "1", "", "", "2"])


class PerformanceTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(studio, "DATA", Path(self.enterContext(tempfile.TemporaryDirectory()))))
        self.enterContext(patch.object(studio, "test_status", {"state":"idle"}))
        studio.initialize()
        studio.cancel.clear()
        self.client = studio.app.test_client()
        self.headers = {"Host":"127.0.0.1", "X-Frameletter":"1"}
        self.scores = {"cpu":{"1":25, "2":40, "6":30}, "gpu":{"1":20, "2":35, "6":90}}
        self.chinese_scores = {"cpu":{"1":21, "2":48, "6":35}, "gpu":{"1":12, "2":24, "6":34}}

    def post(self, route, **options):
        return self.client.post("/api/"+route, headers=self.headers, json=options)

    def wait(self):
        for _ in range(100):
            if studio.current is None:
                return
            time.sleep(.02)
        self.fail("Performance test did not release the workspace")

    def test_preferences(self):
        for invalid in (dict(workers=True),dict(workers=9),dict(workers=-1),dict(device="fast"),
                        dict(workers="6"),dict(detect_changes=1)):
            self.assertEqual(self.post("settings", **invalid).status_code, 400)
        self.post("settings", workers=6, device="gpu", detect_changes=False)
        studio.initialize()
        settings = self.post("settings", fps=8).json
        self.assertEqual((settings["workers"],settings["device"],settings["detect_changes"]),(6,"gpu",False))

    def test_local_batch_limits_and_independent_recommendations(self):
        self.assertEqual(self.client.get("/api/settings",headers=self.headers).json["ocr_batch_size"],8)
        for value in (True, None, 0, 9, 3.5, "4"):
            for route in ("settings", "performance"):
                self.assertEqual(self.post(route,ocr_batch_size=value).status_code,400)
        with studio.db() as c:
            c.execute("INSERT INTO calibration VALUES(2,?)",(json.dumps(self.scores),))
            self.assertFalse(studio.calibration(c,"english"))
        with patch.object(performance,"benchmark",return_value=self.scores) as bench:
            self.post("performance",profile="english",ocr_batch_size=3)
            self.wait()
            self.assertEqual(bench.call_args.args[2],3)
        get=lambda url:self.client.get("/api/"+url,headers=self.headers).json
        self.assertFalse(get("performance")["scores"]["english"])
        self.assertEqual(get("performance?ocr_batch_size=3")["scores"]["english"],self.scores)
        self.assertEqual(get("settings")["ocr_batch_size"],8)
        self.post("settings",ocr_batch_size=3,batch_size=19)
        studio.initialize()
        self.assertEqual(self.post("settings",fps=8).json["ocr_batch_size"],3)
        self.assertEqual(get("performance")["scores"],dict(english=self.scores,chinese={},english_v4={}))
        self.assertEqual(self.post("settings",ocr_batch_size=1).json["batch_size"],19)
        self.assertFalse(get("performance")["scores"]["english"])

    def test_same_width_inference_and_conditional_rechecks(self):
        widths=[320,341,320,341,188,320,342,341,320,320,320,320,320,320,320]
        def read(number):
            frame=engine.np.full((48,widths[number]),number,engine.np.uint8)
            result=engine.read_strip(model,frame)
            if number%2:
                result=engine.read_strip(model,frame[:, :90])
            return result
        model=engine.PaddleStrips(None, "test", [])
        calls=[]
        def infer(reader,width,items):
            self.assertIs(reader,model)
            self.assertTrue(all(max(320,w)==width for w,_ in items))
            calls.append((width,len(items)))
            return [int(image[0,0]) for _,image in items]
        with patch.object(engine,"infer_strips",side_effect=infer):
            for size in (1,3,8):
                calls.clear()
                result=ocr_batch.read_block(read,[(i,) for i in range(len(widths))],size)
                self.assertEqual(result,list(range(len(widths))))
                self.assertEqual(max(n for w,n in calls),size)
                self.assertIn((342,1),calls)

    def test_partial_blocks_and_bounded_prefetch(self):
        from concurrent.futures import Future
        class Inline:
            def submit(self,fn,*args):
                future=Future()
                future.set_result(fn(*args))
                return future
        frames=[(i*250,engine.np.full((20,50),i*25%256,engine.np.uint8)) for i in range(37)]
        def read(items):
            return [(str(int(frame[0,0])),95,None) for frame in items]
        for pixels in (1000,4096*2160):
            with patch.object(pipeline,"segment",read):
                results=list(pipeline.prefetched(iter(frames),Inline(),None,6,pixels,False,8))
                self.assertEqual([(ms,int(item[0])) for ms,item in results],
                                 [(ms,int(frame[0,0])) for ms,frame in frames])

    def test_initial_and_manual_calibration(self):
        with patch.object(performance,"benchmark",return_value=self.scores) as test:
            studio.first_calibration()
            self.wait()
            studio.first_calibration()
            self.assertEqual([call.args[0] for call in test.call_args_list],["english","chinese","english_v4"])
            self.assertEqual(self.post("performance").status_code,200)
            self.wait()
            self.assertEqual(test.call_count,6)
        with patch.object(studio,"current","active"):
            self.assertEqual(self.post("performance").status_code,400)
        with patch.object(performance,"benchmark",side_effect=RuntimeError("internal")):
            self.post("performance")
            self.wait()
        result = self.client.get("/api/performance",headers=self.headers).json
        self.assertEqual(result["state"],"failed")
        self.assertEqual(result["scores"],dict(english=self.scores,chinese=self.scores,english_v4=self.scores))
        self.assertNotIn("internal",str(result))

    def test_v6_refreshes_both_calibrations(self):
        with studio.db() as c:
            for batch in range(1, engine.MAX_OCR_BATCH + 1):
                old_id = 20 + 2 * (8 - batch)
                c.execute("INSERT INTO calibration VALUES(?,?)", (old_id, json.dumps(self.scores)))
                c.execute("INSERT INTO calibration VALUES(?,?)", (old_id - 15, json.dumps(self.chinese_scores)))
            for batch in range(1, engine.MAX_OCR_BATCH + 1):
                self.assertFalse(studio.calibration(c, "english", batch))
                self.assertFalse(studio.calibration(c, "chinese", batch))
                self.assertEqual(studio.calibration(c, "english_v4", batch), self.scores)
        with patch.object(performance, "benchmark", side_effect=[self.scores, self.chinese_scores]) as bench:
            studio.first_calibration()
            self.wait()
            self.assertEqual([call.args[0] for call in bench.call_args_list], ["english", "chinese"])
        with studio.db() as c:
            self.assertEqual(studio.calibration(c, "english"), self.scores)
            self.assertEqual(studio.calibration(c, "chinese"), self.chinese_scores)

    def test_english_benchmark_exercises_real_reader(self):
        strips = performance.sample_strips("eng")
        self.assertTrue(any(engine.caption_panel(frame) is not None for frame in strips))
        with patch.object(engine, "local_read", wraps=engine.local_read) as read, \
             patch.object(engine, "tesseract_read", return_value=("", 0)) as tess:
            self.warmup("eng", engine.ENGLISH_V6, len(strips))
            self.assertEqual(read.call_count, len(strips))
            self.assertGreater(tess.call_count, 0)
            self.assertLess(tess.call_count, len(strips))

    def test_english_prefetch_depth_and_memory_limit(self):
        with patch.object(pipeline, "read_segments") as segments:
            pipeline.prefetched([], None, None, 6, 1202 * 64, True, 8)
            self.assertEqual(segments.call_args.args[3], 448)
            pipeline.prefetched([], None, None, 6, 4096 * 2160, True, 8)
            self.assertEqual(segments.call_args.args[5], 96 * 2**20 // (4096 * 2160))
            pipeline.prefetched([], None, None, 6, 1202 * 64, False, None)
            self.assertEqual(segments.call_args.args[3], 18)

    def test_independent_scores_and_migration(self):
        with studio.db() as c:
            c.execute("INSERT INTO calibration VALUES(1,?)",(json.dumps(self.scores),))
        for profile in ("wrong",[],None,False):
            self.assertEqual(self.post("performance",profile=profile).status_code,400)
        with patch.object(performance,"benchmark",return_value=self.scores):
            self.post("performance",profile="english")
            self.wait()
        with studio.db() as c:
            self.assertEqual(studio.calibration(c,"chinese"),{})
        with patch.object(performance,"benchmark",return_value=self.chinese_scores) as test:
            studio.first_calibration()
            self.wait()
            self.assertEqual([call.args[0] for call in test.call_args_list],["chinese","english_v4"])
        studio.initialize()
        with patch.object(performance,"gpu_adapter",return_value=1), patch.object(performance,"worker_limit",return_value=6):
            result=self.client.get("/api/performance",headers=self.headers).json
            self.assertEqual(result["recommended"],dict(english=dict(device="gpu",workers=6),
                                                       english_v4=dict(device="cpu",workers=2),
                                                       chinese=dict(device="cpu",workers=2)))
        faster={"cpu":{"1":80}}
        with patch.object(performance,"benchmark",side_effect=[RuntimeError("internal"),faster,self.chinese_scores]):
            self.post("performance",profile="all")
            self.wait()
        result=self.client.get("/api/performance",headers=self.headers).json
        self.assertEqual(result["failed"],["english"])
        self.assertEqual(result["scores"],dict(english=self.scores,chinese=faster,english_v4=self.chinese_scores))

    def test_reader_uses_its_own_scores(self):
        with studio.db() as c:
            c.execute("INSERT INTO jobs(id,state,duration) VALUES('test','running',250)")
            for key, scores in (("english",self.scores),("chinese",self.chinese_scores),("english_v4",{"cpu":{"4":80}})):
                c.execute("INSERT INTO calibration VALUES(?,?)",(performance.PROFILES[key],json.dumps(scores)))
            job=studio.job(c,"test")
        def chunks(*args):
            yield 0, []
        with patch.object(performance,"gpu_adapter",return_value=1), patch.object(performance,"worker_limit",return_value=6), \
             patch.object(pipeline,"local_chunks",side_effect=chunks) as reader:
            for lang,model,choice in [("eng",engine.ENGLISH_V6,(1,6)),("chi_sim",engine.CHINESE_V6,(None,2)),
                                      ("eng",engine.ENGLISH_V4,(None,4)),
                                      ("chi_tra",engine.CHINESE_V6,(None,2)),("mya",None,(None,2)),
                                      ("mya","kraken",(None,1)),("mya","burvision",(None,1))]:
                studio.run_local(dict(job,lang=lang,model=model))
                self.assertEqual(reader.call_args.args[1:3],choice)
            self.post("settings",device="gpu",workers=4,ocr_batch_size=5)
            studio.run_local(dict(job,lang="chi_tra",model="ppocr-v5"))
            self.assertEqual(reader.call_args.args[1:3],(1,4))
            self.assertEqual(reader.call_args.args[5],5)
            studio.run_local(dict(job,lang="chi_sim",model="tesseract"))
            self.assertEqual(reader.call_args.args[1:3],(None,4))

    def test_chinese_benchmark_reads_both_scripts(self):
        strips=performance.sample_strips("chi_sim")
        with patch.object(engine,"read_english_lines",side_effect=AssertionError("Wrong model")):
            self.warmup("chi_sim", engine.CHINESE_V6, len(strips))

    def warmup(self, lang, model, count):
        with patch.multiple(performance, _read=None, _lang=None, _spec=None, create=True), \
             patch.object(engine.cv2, "setNumThreads"):
            performance.init_worker(None, lang, readers.resolve(lang, model))
            self.assertEqual(performance.benchmark_batch(count), os.getpid())

    def test_live_sample_queues(self):
        for profile in performance.PROFILES:
            with self.subTest(profile=profile):
                progress=Mock()
                scores=performance.measure(None,1,progress,profile)
                self.assertGreater(scores["1"],0)
                progress.assert_called_once_with("cpu",1)

    def test_gpu_failure_is_limited_to_one_profile(self):
        cpu={"1":30}
        gpu={"1":40}
        with patch.object(performance,"gpu_adapter",return_value=1), \
             patch.object(performance,"measure",side_effect=[cpu,RuntimeError("unavailable"),cpu,gpu,cpu,gpu]):
            self.post("performance")
            self.wait()
        with studio.db() as c:
            self.assertEqual(studio.calibration(c,"english"),{"cpu":cpu})
            self.assertEqual(studio.calibration(c,"chinese"),{"cpu":cpu,"gpu":gpu})

    def test_auto_and_overrides(self):
        with patch.object(performance,"gpu_adapter",return_value=1), patch.object(performance,"worker_limit",return_value=6):
            self.assertEqual(performance.choose("auto",0,self.scores),(1,6))
            self.assertEqual(performance.choose("cpu",0,self.scores),(None,2))
            self.assertEqual(performance.choose("auto",2,self.scores),(None,2))
            self.assertEqual(performance.choose("gpu",4,self.scores),(1,4))
            self.assertEqual(performance.choose("gpu",0,self.scores,neural=False),(None,2))
            with patch.object(performance,"worker_limit",return_value=2):
                self.assertEqual(performance.choose("auto",0,self.scores),(None,2))
        with patch.object(performance,"gpu_adapter",return_value=None):
            self.assertEqual(performance.choose("gpu",6,self.scores),(None,6))
            self.assertEqual(performance.choose("auto",0,{}),(None,1))

    def test_retry_from_checkpoint(self):
        with studio.db() as c:
            c.execute("INSERT INTO jobs(id,state,duration) VALUES('test','running',12500)")
            c.execute("INSERT INTO calibration VALUES(?,?)",(performance.PROFILES["english"],json.dumps(self.scores)))
            job=studio.job(c,"test")
        attempts=[]

        def chunks(j, adapter, count, detect, cancel, batch):
            attempts.append((adapter,count,j["pos"],detect))
            if adapter is not None:
                yield 0, [(0,("First",97,None)), (11750,("Second",94,None))]
                raise pipeline.WorkerError("test failure")
            yield 12000, [(12000,("Second",94,None)), (12250,("Third",99,None))]

        with patch.object(performance,"gpu_adapter",return_value=1), patch.object(performance,"worker_limit",return_value=6), \
             patch.object(pipeline,"local_chunks",chunks):
            studio.run(job,"")
        self.assertEqual(attempts,[(1,6,0,True),(None,2,12000,True)])
        with studio.db() as c:
            self.assertEqual([r[0] for r in c.execute("SELECT text FROM cues ORDER BY start")],["First","Second","Third"])
            saved=studio.job(c,"test")
            self.assertEqual((saved["state"],saved["pos"]),("complete",12500))
            self.assertIn("CPU",saved["notice"])

    def test_stable_segments_and_changed_digits(self):
        ink=engine.np.zeros((40,200),dtype="uint8")
        ink[5:25,20:100]=255
        self.assertTrue(pipeline.stable(ink,ink))
        digit=ink.copy()
        digit[10:16,65:68]=0
        self.assertFalse(pipeline.stable(ink,digit))
        with patch.object(performance,"read_frame",return_value=("Stable",94,ink)) as read:
            self.assertEqual(len(pipeline.segment([ink]*6)),6)
            self.assertEqual(read.call_count,2)
            read.reset_mock()
            read.return_value=("Uncertain",78,ink)
            pipeline.segment([ink]*6)
            self.assertEqual(read.call_count,6)


class EnglishPunctuationTest(unittest.TestCase):
    box = (20, 5, 160, 32)

    def frame(self, width=0):
        image = engine.np.zeros((48, 234), dtype="uint8")
        image[20:23, 182:182+width] = 255
        return image

    def test_dash_width_and_alignment(self):
        def read(text, width, center=117):
            return punctuation.correct_line(text, self.frame(width), self.box, True, center)
        self.assertEqual(read("Good-", 32), "Good—")
        self.assertEqual(read("Good-", 9), "Good-")
        self.assertEqual(read("well-being.", 32), "well-being.")
        self.assertEqual(read("Good", 32), "Good—")
        self.assertEqual(read("Good", 32, 100), "Good")
        self.assertEqual(read("42-", 32), "42-")

    def test_curved_and_straight_strokes(self):
        def read(text, strokes):
            image = self.frame()
            for x, bend in strokes:
                image[5:13, x:x+2] = 255
                image[7:11, x+1+bend] = 255
            return punctuation.correct_line(text, image, self.box, True, 100)
        self.assertEqual(read("don't", [(115, 1)]), "don’t")
        self.assertEqual(read("don't", [(115, 0)]), "don't")
        self.assertEqual(read("don't", [(56, 1)]), "don't")
        self.assertEqual(read("don't", [(115, 1), (121, 1)]), "don't")
        self.assertEqual(read('"hello"', [(20,-2), (25,-2), (165,1), (171,1)]), '“hello”')
        self.assertEqual(read('"hello”', [(20,-2), (25,-2), (165,1), (171,1)]), '“hello”')
        self.assertEqual(read('“hello"', [(20,-2), (25,-2), (165,1), (171,1)]), '“hello”')
        self.assertEqual(read('"hello”', [(20,0), (25,0), (165,1), (171,1)]), '"hello”')

    def test_votes_and_checkpoint(self):
        def check(before, after, text="Wait-"):
            reader = punctuation.Punctuation()
            for width in before:
                reader.observe(self.frame(width))
            saved = json.loads(json.dumps(reader.checkpoint("Wait-")))
            reader = punctuation.Punctuation(saved)
            for width in after:
                reader.observe(self.frame(width))
            cue = dict(text=text, original=text)
            reader.finish(cue)
            self.assertEqual(cue["text"], cue["original"])
            return cue["text"]
        with patch.object(punctuation, "line_boxes", return_value=[self.box]):
            self.assertEqual(check([32], []), "Wait-")
            self.assertEqual(check([32], [32]), "Wait—")
            self.assertEqual(check([32], [9]), "Wait-")
            self.assertEqual(check([32, 32], [9, 9]), "Wait-")
            self.assertEqual(check([32, 32], [32], "Stop-"), "Stop-")
            self.assertEqual(check([], [9, 32, 32]), "Wait—")
            self.assertEqual(check([], [32, 32, 9, 32, 9, 32, 32, 32, 32]), "Wait—")

    def test_reused_readings_keep_independent_images(self):
        frames = [(i*250, self.frame(width)) for i, width in enumerate([32, 9, 32])]
        pool = Mock()
        pool.submit.return_value.result.return_value = [("Wait-", 99, None)]
        with patch.object(engine, "same_frame", side_effect=[False, True, True]):
            rows = list(pipeline.read_segments(frames, pool, True, 2, 4, 16, 12000, keep_frames=True))
        pool.submit.assert_called_once()
        self.assertEqual(len(rows), 3)
        for (ms, item), (timestamp, frame) in zip(rows, frames):
            self.assertEqual(ms, timestamp)
            self.assertIs(item[3], frame)

    def test_saved_result_includes_final_cue_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(studio, "DATA", Path(tmp)), \
             patch.object(punctuation, "line_boxes", return_value=[self.box]), \
             patch.object(engine, "review_crop", side_effect=AssertionError("unexpected seek")):
            studio.initialize()
            studio.cancel.clear()
            with studio.db() as c:
                c.execute("INSERT INTO jobs(id,state,duration,fps) VALUES('punct','running',12750,4)")
                job = studio.job(c, "punct")

            def chunks(start, labels):
                yield start, [(ms, (word, 98, None, self.frame(32))) for ms, word in labels]

            studio.consume(job, chunks(0, [(11750, "First-")]))
            with studio.db() as c:
                job = studio.job(c, "punct")
            studio.consume(job, chunks(12000, [(12000, "First-"), (12250, "Last"), (12500, "Last")]))
            with studio.db() as c:
                self.assertEqual(studio.smart_rows(c, "punct"),
                                 [(11750, 12250, "First—", 98), (12250, 12750, "Last—", 98)])


class SmartReviewTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(studio, "DATA", Path(self.enterContext(tempfile.TemporaryDirectory()))))
        studio.initialize()
        self.enterContext(patch.object(studio, "source"))
        self.enterContext(patch.object(engine, "review_crop", side_effect=lambda job, ms: ms))
        self.enterContext(patch.object(codex_review, "command"))
        self.enterContext(patch.object(studio.agy_review, "command"))
        self.client = studio.app.test_client()
        self.headers = {"Host": "127.0.0.1", "X-Frameletter": "1"}
        self.rows = [(0, 1000, "第一句。", 100), (2000, 3000, "第二句。", 73)]
        with studio.db() as c:
            c.execute("INSERT INTO jobs(id,name,state,duration,lang,pos) VALUES('src','test.mp4','complete',3000,'chi_sim',3000)")
            c.executemany("INSERT INTO cues(job,start,end,text,original,score) VALUES('src',?,?,?,?,?)",
                          [(a,b,t,t,s) for a,b,t,s in self.rows])

    def post(self, route, **data):
        return self.client.post("/api/"+route, headers=self.headers, json=data)

    def get(self, route):
        return self.client.get("/api/"+route, headers=self.headers).json

    def wait(self, response):
        self.assertEqual(response.status_code, 200, response.json)
        ident = response.json["job"]["id"]
        for _ in range(500):
            if studio.current is None:
                with studio.db() as c:
                    return studio.public(studio.job(c, ident))
            time.sleep(.02)
        self.fail("Timed out waiting for Smart review")

    def cache(self, selected=(1,), gaps=((1000, 2000),), selective=True):
        with studio.db() as c:
            studio.cache_analysis(c,"src",dict(signature=studio.smart.signature(self.rows,selective),
                                               selected=selected,gaps=gaps))

    def test_settings_and_invalidation(self):
        options = self.get("settings")
        self.assertEqual([options["smart_"+lang+"_"+key] for lang in ("english","chinese")
                          for key in ("parallel","selective","combine")], [True,False,False,True,True,True])
        self.assertEqual(self.post("settings",smart_chinese_parallel=1).status_code,400)
        self.cache()
        self.assertEqual(self.get("jobs/src/smart"),dict(lines=1,gaps=1))
        self.post("settings",smart_chinese_selective=False,smart_english_combine=True)
        self.assertIsNone(self.get("jobs/src/smart")["lines"])
        self.assertTrue(self.post("settings",smart_chinese_selective=True).json["smart_english_combine"])
        with studio.db() as c:
            c.execute("UPDATE cues SET text='manual' WHERE start=0")
        self.assertIsNone(self.get("jobs/src/smart")["lines"])

    def test_combined_approval(self):
        self.cache()
        with patch.object(studio.smart, "analyze",side_effect=AssertionError("unexpected scan")), \
             patch.object(codex_review, "review_batch", return_value=["修改。","添加。"]) as send:
            j = self.wait(self.post("jobs/src/review",scope="smart",count=2,provider="codex"))
        self.assertEqual((j["state"], j["calls"],j["review"]["done"],j["review"]["added"]),("complete",1,1,1))
        self.assertEqual(send.call_args.args[0],[2500,1500])
        self.assertFalse({"smart_ids","smart_source","gap_answers","gap_ranges"} & j["review"].keys())
        route = "jobs/"+j["id"]+"/"
        def export():
            return self.client.get("/api/"+route+"export/srt",headers=self.headers).get_data(as_text=True)
        self.assertNotIn("添加",export())
        self.assertIn("第二句",export())
        for r in self.get(route+"cues"):
            if r["proposal"]:
                choice = "keep" if r["text"] else "approve"
                self.assertEqual(self.post(route+"suggestions",proposal=r["proposal"],choice=choice).status_code,200)
        self.assertIn("添加",export())
        self.assertIn("第二句",export())
        self.assertEqual(len(self.get("jobs/src/cues")),2)

    def test_unprepared_and_zero_selection(self):
        with patch.object(studio.smart, "analyze", return_value=dict(selected=[],gaps=[[1000,2000]],
                signature=studio.smart.signature(self.rows,True))) as scan, \
             patch.object(studio.agy_review,"review_batch",return_value=["添加。"]) as send:
            j=self.wait(self.post("jobs/src/review",scope="smart",count=2,provider="agy"))
            self.assertEqual((j["state"],j["calls"],j["review"]["total"]),("complete",1,0))
            j=self.wait(self.post("jobs/src/review",scope="smart",count=2,provider="agy",scan_gaps=False))
            self.assertEqual((j["state"],j["calls"],scan.call_count,send.call_count),("complete",0,1,1))

    def test_english_and_gemini(self):
        with studio.db() as c:
            c.execute("UPDATE jobs SET lang='eng'")
        self.cache(selective=False,gaps=())
        with patch.object(english_gaps,"candidates",return_value=[(1000,2000)]), \
             patch.object(studio,"settings",return_value=("mock","test",10)), \
             patch.object(engine,"gemini_batch",side_effect=lambda crops,*args:["New"]*len(crops)) as send:
            for combine in (False,True):
                self.post("settings",smart_english_combine=combine)
                j=self.wait(self.post("jobs/src/review",scope="smart",count=2,provider="gemini"))
                self.assertEqual((j["state"],j["calls"]),("complete",1 if combine else 2))
            self.assertEqual(send.call_count,3)

    def test_mixed_batch_resume(self):
        self.cache(selected=(0,1),gaps=((1100,1300),(1500,1900)))
        self.post("settings",codex_batch_size=3)
        with patch.object(codex_review,"review_batch",side_effect=[["第一句。","第二句。","补充。"],
                codex_review.CodexError("Paused"),["后面。"]]) as send:
            j=self.wait(self.post("jobs/src/review",scope="smart",count=2,provider="codex"))
            self.assertEqual((j["state"],j["review"]["gap_done"]),("paused",1))
            j=self.wait(self.post("jobs/"+j["id"]+"/review",resume=True))
            self.assertEqual((j["state"],j["review"]["added"]),("complete",2))
            self.assertEqual([c.args[0] for c in send.call_args_list],[[500,2500,1200],[1700],[1700]])

    def test_signals(self):
        rows=[(0,1000,"Yes,Father.",100),(1000,2000,"Hello world.",100),
              (2000,2300,"77",100),(2300,3300,"Hello world.",100),(3300,4600,"Fine.",100)]
        self.assertEqual(studio.smart.select(rows,True,set()),[0,1,2,3])
        self.assertEqual(studio.smart.select(rows,True,{(3300,4600)}),list(range(5)))
        self.assertTrue(studio.smart.signals((0,1400,"下一句。",95),False)[1])
        self.assertFalse(studio.smart.signals((0,1400,"下一句。",100),False)[1])


class WorkspaceTest(unittest.TestCase):
    def test_refresh_waits_for_active_job(self):
        with patch.object(local_server, "revision", return_value=(1,)) as revision, \
             patch.object(local_server, "load_update", return_value=studio) as update:
            client = Client(local_server.Workspace(studio))
            url = local_server.URL
            self.assertEqual(client.get("/", base_url=url).status_code, 200)
            update.assert_not_called()
            revision.return_value = (2,)
            with patch.object(studio, "current", "busy"):
                self.assertEqual(client.get("/", base_url=url).status_code, 200)
                update.assert_not_called()
            for _ in range(2):
                self.assertEqual(client.get("/", base_url=url).status_code, 200)
            update.assert_called_once_with()

    def test_failed_update_can_be_retried(self):
        with patch.object(local_server, "revision", side_effect=[(1,), (2,), (2,)]), \
             patch.object(local_server, "load_update", side_effect=[ValueError("private"), studio]):
            client = Client(local_server.Workspace(studio))
            with self.assertLogs(level="ERROR"):
                failed = client.get("/", base_url=local_server.URL)
            self.assertEqual(failed.status_code, 503)
            self.assertNotIn(b"private", failed.data)
            self.assertEqual(client.get("/", base_url=local_server.URL).status_code, 200)


def make_clip(folder, lang, lines, spans, fps=8):
    if lang == "mya":
        # libass shapes the stacked Myanmar glyphs even on Windows Pillow
        # builds without complex text layout. Only the burned pixels go to OCR.
        start = 0
        cues = []
        for line, seconds in zip(lines, spans):
            end = start + round(1000 * seconds)
            if line:
                cues.append(
                    f"{len(cues)+1}\n{engine.stamp(start)} --> {engine.stamp(end)}\n{line}\n"
                )
            start = end
        (folder / "burmese.srt").write_text("\n".join(cues), encoding="utf-8")
        video = folder / "mya.mkv"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                f"color=c=0x23282d:s=640x180:r={fps}",
                "-t",
                str(start / 1000),
                "-vf",
                "subtitles=burmese.srt:force_style='FontName=Myanmar Text,FontSize=52,MarginV=0,Outline=0,Shadow=0'",
                "-c:v",
                "libx264",
                "-threads",
                "1",
                str(video),
            ],
            cwd=folder,
            check=True,
        )
        return video
    font = ImageFont.truetype(
        str(
            Path(os.environ["WINDIR"])
            / "Fonts"
            / {"eng": "arial.ttf", "chi_sim": "msyh.ttc", "chi_tra": "msjh.ttc"}[lang]
        ),
        32,
    )
    image_paths = []
    for i, line in enumerate(lines):
        im = Image.new("RGB", (640, 180), (35, 40, 45))
        ImageDraw.Draw(im).text((320, 149), line, font=font, fill="white", anchor="mm")
        p = folder / f"{lang}{i}.png"
        im.save(p)
        image_paths.append(p)
    file = folder / f"{lang}.mkv"
    proc = subprocess.Popen(
        [
            "ffmpeg",
            "-loglevel",
            "error",
            "-f",
            "image2pipe",
            "-framerate",
            str(fps),
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            "-pix_fmt",
            "yuv420p",
            str(file),
        ],
        stdin=subprocess.PIPE,
    )
    for p, seconds in zip(image_paths, spans):
        data = p.read_bytes()
        for _ in range(round(seconds * fps)):
            proc.stdin.write(data)
    proc.stdin.close()
    assert proc.wait() == 0
    return file


class ReopenTest(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(studio, "DATA", self.folder))
        self.enterContext(patch.object(studio, "pending_open", None))
        studio.initialize()
        self.http = studio.app.test_client()
        self.headers = {"Host": "127.0.0.1", "X-Frameletter": "1"}
        self.path = make_clip(self.folder, "eng", ["Example"], [1])
        self.ident = studio.import_video(self.path)
        with studio.db() as c:
            c.execute("UPDATE jobs SET state='complete',region='[0,0.6,1,0.3]'")
            studio.insert_cue(c, self.ident, dict(start=50, end=800, text="Edited", original="OCR", score=90))
        dest = self.folder / "Media"
        dest.mkdir()
        self.moved = self.path.rename(dest / "renamed.mkv")

    def choose(self):
        with patch.object(studio, "pick_video", return_value=self.moved):
            response = self.http.post("/api/open", json={}, headers=self.headers)
        self.assertEqual(response.status_code, 200, response.data)
        self.assertNotIn("fingerprint", response.get_data(as_text=True))
        self.assertNotIn("path", response.get_data(as_text=True))
        return response.json

    def resolve(self, choice, action="load", **options):
        return self.http.post("/api/open/resolve", headers=self.headers, json=dict(
            selection=choice["selection"], id=self.ident, action=action, **options))

    def test_reconnect_and_separate_rerun(self):
        os.utime(self.moved, (1600000000, 1600000000))
        choice = self.choose()
        self.assertTrue(choice["matches"][0]["verified"])
        with studio.db() as c:
            self.assertEqual(studio.job(c, self.ident)["path"], str(self.path))
            self.assertEqual(c.execute("SELECT count(*) FROM jobs").fetchone()[0], 1)
        saved = self.resolve(choice).json["job"]
        self.assertEqual((saved["id"], saved["name"]), (self.ident, self.moved.name))
        self.assertEqual(self.resolve(choice).status_code, 400)
        new = self.resolve(self.choose(), "extract").json["job"]
        self.assertNotEqual(new["id"], self.ident)
        self.assertEqual((new["state"], new["region"]), ("ready", saved["region"]))
        self.assertEqual(len(self.choose()["matches"]), 1)
        with studio.db() as c:
            self.assertEqual(studio.source(studio.job(c, self.ident)), self.moved)
            self.assertEqual(c.execute("SELECT count(*) FROM cues WHERE job=?", (new["id"],)).fetchone()[0], 0)
        url = "/api/jobs/" + self.ident
        self.assertIn(b"Edited", self.http.get(url + "/export/srt", headers=self.headers).data)
        self.assertEqual(self.http.get(url + "/frame", headers=self.headers).status_code, 200)

    def test_legacy_confirmation_and_related_review(self):
        other = studio.import_video(self.moved)
        with studio.db() as c:
            c.execute("UPDATE jobs SET fingerprint=NULL,path=?", (str(self.path),))
            c.execute("UPDATE jobs SET state='paused',review='{}' WHERE id=?", (other,))
        choice = self.choose()
        self.assertEqual([m["id"] for m in choice["matches"]], [self.ident, other])
        self.assertFalse(choice["matches"][0]["verified"])
        self.assertEqual(self.resolve(choice).status_code, 400)
        self.assertEqual(self.resolve(choice, confirm=True).status_code, 200)
        with studio.db() as c:
            self.assertEqual(studio.source(studio.job(c, other)), self.moved)
        self.assertTrue(all(m["verified"] for m in self.choose()["matches"]))

    def test_different_contents_and_stale_choice(self):
        choice = self.choose()
        version = self.moved.stat()
        data = bytearray(self.moved.read_bytes())
        data[-1] ^= 1
        self.moved.write_bytes(data)
        os.utime(self.moved, (1600000000, 1600000000))
        self.assertEqual(self.resolve(choice).status_code, 400)
        os.utime(self.moved, ns=(version.st_atime_ns, version.st_mtime_ns))
        self.assertNotEqual(self.choose()["id"], self.ident)


class SubtitleRegionTest(unittest.TestCase):
    def test_detection_respects_range_and_preserves_job(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(studio, "DATA", Path(tmp)):
            studio.initialize()
            path = make_clip(Path(tmp), "eng", ["Intro", "First test", "The second one", "Credits"], [1]*4)
            ident = studio.import_video(path)
            client = studio.app.test_client()
            headers = {"Host":"127.0.0.1", "X-Frameletter":"1"}

            def detect(**options):
                return client.post(f"/api/jobs/{ident}/detect-region", headers=headers, json=options)

            with studio.db() as c:
                before = studio.job(c, ident)
            for invalid in [dict(lang="other"), dict(lang=[]), dict(lang="eng", ocr_start=True),
                            dict(lang="eng", ocr_start=2000, ocr_end=1000),
                            dict(lang="eng", ocr_end=4001)]:
                self.assertEqual(detect(**invalid).status_code, 400)
            with patch.object(studio.subtitle_region, "sample_frame",
                              wraps=studio.subtitle_region.sample_frame) as decode:
                result = detect(lang="eng", ocr_start=1000, ocr_end=3000).json
                self.assertEqual(len(decode.call_args_list), result["sampled"])
                self.assertTrue(all(1000 <= c.args[1] < 3000 for c in decode.call_args_list))
            self.assertTrue(all(1000 <= t < 3000 for t in result["examples"]))
            x,y,w,h = result["region"]
            self.assertTrue(0 <= x < .3 and .5 < y < .79 and .88 < y+h <= 1 and .72 < x+w <= 1)
            with patch.object(studio.subtitle_region,"detect",side_effect=RuntimeError("private")):
                failed = detect(lang="eng")
                self.assertEqual(failed.status_code,400)
                self.assertNotIn(b"private",failed.data)
            with studio.db() as c:
                self.assertEqual(before, studio.job(c,ident))
            self.assertEqual(len(studio.subtitle_region.sample_times(0,4*3600*1000)),20)

    def test_detect_top_ignore_static_watermark_and_blank(self):
        detector = studio.subtitle_region
        font = ImageFont.truetype(str(Path(os.environ["WINDIR"])/"Fonts"/"arial.ttf"), 25)
        frames = []
        for i, text in enumerate(["First line", "A different sentence", "Another phrase"]):
            image = Image.new("L", (640,360), 18)
            draw = ImageDraw.Draw(image)
            draw.text((320,38),text,font=font,fill=245,anchor="mm")
            draw.text((320,320),"Constant watermark",font=font,fill=245,anchor="mm")
            frames.append((i,engine.np.asarray(image)))
        model = engine.installed_english_model()
        with engine.tesserocr.PyTessBaseAPI(path=str(engine.MODELS),lang="eng",
                                            psm=engine.tesserocr.PSM.SINGLE_LINE) as api:
            result = detector.locate(frames,"eng",model,api)
            self.assertIsNotNone(result)
            self.assertLess(result["region"][1]+result["region"][3],.25)
            self.assertIsNone(detector.locate([(i,frames[0][1]) for i in range(4)],"eng",model,api))
            self.assertIsNone(detector.locate([(0,engine.np.zeros((360,640),"uint8"))],"eng",model,api))

    def test_detect_language_packs(self):
        with tempfile.TemporaryDirectory() as tmp:
            for lang,lines in [("chi_sim",["我们学习中文","请打开这扇门"]),
                               ("chi_tra",["我們學習中文","請打開這扇門"]),
                               ("mya",["မင်္ဂလာပါ","ကျေးဇူးတင်ပါတယ်"])]:
                with self.subTest(lang=lang):
                    video=make_clip(Path(tmp),lang,lines,[1,1])
                    region=studio.subtitle_region.detect(dict(path=video,width=640,height=180),0,2000,lang)
                    self.assertIsNotNone(region["region"])
                    _,y,_,h=region["region"]
                    self.assertLess(y,.83)
                    self.assertGreater(y+h,.90)


class ExtractionTest(unittest.TestCase):
    def test_chinese_mixed_script_codes(self):
        normalize = chinese.normalize_caption
        self.assertEqual(normalize("八G，ハH，ハJ?"), "八G，八H，八J？")
        self.assertEqual(normalize("ハK、八L!"), "八K、八L！")
        for original in ("ハロー", "八月去ハワイ", "ハA，ハB?", "八A，ハABC", "B8?"):
            self.assertEqual(normalize(original), original)

    def test_chinese_mixed_punctuation(self):
        normalize = chinese.normalize_caption
        self.assertEqual(normalize("什么……?"), "什么……？")
        self.assertEqual(normalize("去3号站台B!"), "去3号站台B！")
        self.assertEqual(normalize('“甲"和"乙”！'), '"甲"和"乙"！')
        for original in ('“甲”和“乙”', '"甲"和"乙"', '“你好”', "3.50元", "What?!"):
            self.assertEqual(normalize(original), original)

    def test_chinese_review_ignores_only_formatting(self):
        for lang in ("chi_sim", "chi_tra"):
            for original, draft in [
                ("谢谢阿姨！我的手机快没电了。", "谢谢阿姨! 我的手机快没电了。"),
                ("護照給我看一下，好嗎？", "護照給我看一下, 好嗎?"),
                ("十个电话？！", "十个电话? !"),
                ("凉了也好吃。", " 凉了 也\u3000好吃。 "),
                ("你好！\n再见。", "你 好!\n 再见。"),
            ]:
                self.assertIsNone(chinese.review_draft(lang, original, draft))
            for original, draft in [
                ("好。", "好！"), ("好的", "好的。"), ("去…", "去……"),
                ("你好\n再见", "你好再见"), ("你好 New York", "你好 NewYork"),
                ("编号 12 34", "编号 1234"), ("第１次", "第1次"),
                ("你好", ""), ("", "新字幕"),
            ]:
                self.assertIsNotNone(chinese.review_draft(lang, original, draft))
            self.assertEqual(chinese.review_draft(lang, "你好！再件。", "你好! 再见。"), "你好！再见。")
        for lang in ("eng", "mya"):
            self.assertEqual(chinese.review_draft(lang, "好吗？", "好 吗?"), "好 吗?")

    def test_chinese_review_punctuation(self):
        cases = [
            ('还有，她说“好”，不一定是真的好。', '还有,她说"好",不一定是真的好.', None),
            ('你就说：“我去一下洗手间。“', '你就说:"我去一下洗手间."', '你就说：“我去一下洗手间。”'),
            ('她说:“再件!”', '她说："再见!"', '她说：“再见！”'),
            ('原文', '他說:"她說\'好\'!"\n走嗎?我等...再走.', '他說：“她說‘好’！”\n走嗎？我等……再走。'),
            ('原文', '今天(周一);明天--再见!', '今天（周一）；明天——再见！'),
            ('原文', '时间:10:30,价格:1,250.50元!', '时间：10:30，价格：1,250.50元！'),
            ('原文', "他说:Don't panic, OK?\nA-1 (US)", "他说：Don't panic, OK?\nA-1 (US)"),
            ('原文', '邮件:a.b@example.com', '邮件：a.b@example.com'),
            ('原文', '看:https://a.test/中文(a)?q=3.5&v=1', '看：https://a.test/中文(a)?q=3.5&v=1'),
            ('好。', '好?', '好？'), ('', '来了!', '来了！'), ('好。', '', ''),
        ]
        for lang in ("chi_sim", "chi_tra"):
            for old, raw, expected in cases:
                with self.subTest(lang=lang, raw=raw):
                    self.assertEqual(chinese.review_draft(lang, old, raw), expected)
                    if expected:
                        self.assertEqual(chinese.review_draft(lang, old, expected), expected)
        for lang in ("eng", "mya"):
            self.assertEqual(chinese.review_draft(lang, 'old', '他说:"好!"'), '他说:"好!"')

    def test_review_prompt_for_both_providers(self):
        frame = engine.np.zeros((24, 100), dtype="uint8")
        answer = [{"id": 1, "text": "NONE"}]
        for lang in engine.LANGUAGES:
            with patch.object(engine, "gemini_request", return_value=json.dumps(answer)) as send:
                engine.gemini_batch([frame], lang, "dummy", "test")
                batch = send.call_args.args[0][0]["text"]
                engine.gemini(frame, lang, "dummy", "test")
                single = send.call_args.args[0][0]["text"]
            with patch.object(codex_review, "session") as session:
                rpc = session.return_value.__enter__.return_value
                rpc.call.side_effect = [{"config": {}}, {"thread": {"id": "t"}}, {"turn": {"id": "u"}}]
                rpc.result.return_value = answer
                codex_review.review_batch([frame], lang, "test", None)
                codex = rpc.call.call_args.args[1]["input"][0]["text"]
            for prompt in (batch, single, codex):
                self.assertIn(engine.LANGUAGES[lang], prompt)
                if lang in ("chi_sim", "chi_tra"):
                    for token in ["，。！？：；、", "“好！”", "……", "URLs", "3.50"]:
                        self.assertIn(token, prompt)
                else:
                    self.assertNotIn("Chinese punctuation", prompt)
                    self.assertIn("Preserve script, punctuation and line breaks.", prompt)
                    if lang == "mya":
                        for rule in ("Never fix spelling", "visible gaps", "stacked consonants"):
                            self.assertIn(rule, prompt)

    def test_chinese_review_filters_saved_and_new_suggestions(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(studio, "DATA", Path(tmp)):
            studio.initialize()
            with studio.db() as c:
                c.execute("INSERT INTO jobs(id,state,lang) VALUES('old','complete','chi_tra')")
                for i, (text, draft, proposal) in enumerate([
                    ("真的？", "真的?", 1), ("下雨！", "下雨!", 2), ("下雨", "下雨!", 2),
                    ("謝謝！", None, None), ("要走了。", "", 5), ("", "新字幕", 6),
                ], 1):
                    c.execute("INSERT INTO cues(id,job,text,draft,proposal) VALUES(?,'old',?,?,?)",
                              (i, text, draft, proposal))
                studio.insert_cue(c, "old", dict(start=1,end=2,text="好！",original="好！",score=74,draft="好!"))
            studio.initialize()
            studio.initialize()
            with studio.db() as c:
                rows = c.execute("SELECT text,draft,proposal FROM cues ORDER BY id").fetchall()
                self.assertEqual([r["proposal"] for r in rows], [None,2,2,None,5,6,None])
                self.assertEqual(tuple(rows[0]), ("真的？",None,None))
                self.assertEqual(tuple(rows[-1]), ("好！",None,None))

            studio.cancel.clear()
            for provider in ("codex", "gemini"):
                with studio.db() as c:
                    c.execute("INSERT INTO jobs(id,state,lang) VALUES(?,'running','chi_sim')", (provider,))
                    for i,text in enumerate(("好的！再见。", "太家好！")):
                        studio.insert_cue(c, provider, dict(start=i*2000,end=i*2000+1000,
                                          text=text,original=text,score=85))
                    j = studio.job(c, provider)
                progress = dict(provider=provider, scope="all", total=2, done=0, changed=0, removed=0)
                target = codex_review if provider=="codex" else engine
                method = "review_batch" if provider=="codex" else "gemini_batch"
                with patch.object(studio, "source"), patch.object(engine, "review_crop"), \
                     patch.object(target, method, return_value=["好的! 再见。", "大 家好!"]):
                    studio.review_lines(j, "", progress, 10)
                with studio.db() as c:
                    rows = c.execute("SELECT text,draft,reviewed FROM cues WHERE job=? ORDER BY start",
                                     (provider,)).fetchall()
                    self.assertEqual([tuple(r) for r in rows], [("好的！再见。",None,1),("太家好！","大家好！",1)])
                    self.assertEqual((progress["done"],progress["changed"]), (2,1))

    def test_delete_batch_undo_and_export(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(studio, "DATA", Path(tmp)):
            studio.initialize()
            client = studio.app.test_client()
            headers = {"Host": "127.0.0.1", "X-Frameletter": "1"}
            def edit(ident="a", **body):
                return client.post(f"/api/jobs/{ident}/edit", headers=headers, json=body)
            def lines(ident="a"):
                return client.get(f"/api/jobs/{ident}/cues?withUndo=1", headers=headers).json
            def export(fmt):
                return client.get(f"/api/jobs/a/export/{fmt}", headers=headers).data
            with studio.db() as c:
                for ident in ("a", "b"):
                    c.execute("INSERT INTO jobs(id,name,state,duration) VALUES(?,?,'complete',9000)",
                              (ident, ident+".mp4"))
                for i, text in enumerate(["早上好！", "你好", "第三行", "Other"], 1):
                    c.execute("""INSERT INTO cues(job,start,end,text,original,score,reviewed)
                                 VALUES(?,?,?,?,?,?,?)""", ("b" if i==4 else "a", i*1000,
                                 i*1000+900, text, "OCR", 65+i, i%2))
            before = lines()
            exports = [export(fmt) for fmt in ("srt", "txt")]
            self.assertEqual(edit(delete=True, ids=[3, 1]).status_code, 200)
            undo = lines()["undo"]
            self.assertEqual(undo["amount"], 2)
            self.assertEqual(export("txt").decode().strip(), "你好")
            self.assertTrue(export("srt").startswith(b"1\r\n00:00:02,000"))
            self.assertIsNone(lines("b")["undo"])
            self.assertEqual(edit("b", undo=undo["id"]).status_code, 400)
            for ids in ([2,4], [2,99], [2,2], [], [True], ["2"], None):
                self.assertEqual(edit(delete=True, ids=ids).status_code, 400)
            self.assertEqual(lines()["undo"], undo)
            studio.initialize()
            self.assertEqual(edit(undo=undo["id"]).status_code, 200)
            self.assertEqual(lines(), before)
            self.assertEqual([export(fmt) for fmt in ("srt", "txt")], exports)
            self.assertEqual(edit(undo=undo["id"]).status_code, 400)
            self.assertEqual(edit(delete=True, id=1).status_code, 200)
            first = lines()["undo"]["id"]
            self.assertEqual(edit(delete=True, ids=[2,3]).status_code, 200)
            self.assertEqual(lines()["rows"], [])
            self.assertEqual(edit(undo=first).status_code, 400)
            self.assertEqual(edit(undo=lines()["undo"]["id"]).status_code, 200)
            self.assertEqual(lines()["rows"], before["rows"][1:])

    def test_delete_protected_and_reused_ids(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(studio, "DATA", Path(tmp)):
            studio.initialize()
            client = studio.app.test_client()
            headers = {"Host": "127.0.0.1", "X-Frameletter": "1"}
            def edit(**body):
                return client.post("/api/jobs/a/edit", headers=headers, json=body).status_code
            with studio.db() as c:
                c.execute("INSERT INTO jobs(id,state,duration) VALUES('a','complete',10000)")
                c.execute("INSERT INTO cues(job,start,end,text,proposal,draft) VALUES('a',1,15,'A',1,'B')")
                c.execute("INSERT INTO cues(job,start,end,text) VALUES('a',20,30,'C')")
            self.assertEqual(edit(delete=True, ids=[1,2]), 400)
            self.assertEqual(edit(delete=True, id=2), 200)
            with studio.db() as c:
                undo = c.execute("SELECT id FROM cue_deletions").fetchone()[0]
                c.execute("UPDATE jobs SET state='running'")
            self.assertEqual(edit(undo=undo), 400)
            with studio.db() as c:
                c.execute("UPDATE jobs SET state='paused',review='{}'")
            self.assertEqual(edit(undo=undo), 400)
            with studio.db() as c:
                c.execute("UPDATE jobs SET state='complete',review=NULL")
            self.assertEqual(edit(text="D", start=50, end=60), 200)
            self.assertEqual(edit(undo=undo), 200)
            with studio.db() as c:
                rows = c.execute("SELECT text,draft FROM cues ORDER BY start").fetchall()
                self.assertEqual(list(map(tuple, rows)), [("A","B"),("C",None),("D",None)])

    def test_chinese_clipped_background(self):
        mask = engine.np.zeros((80, 180), "uint8")
        mask[-8:, 80:86] = 255
        # Only reject tiny clipped components from the low-contrast fallback.
        self.assertFalse(chinese.find_bands(mask.copy(), outlined=False)[1])
        self.assertTrue(chinese.find_bands(mask.copy(), outlined=True)[1])
        self.assertTrue(chinese.find_bands(engine.np.roll(mask, -25, axis=0), outlined=False)[1])
        mask[-24:, 72:90] = 255
        self.assertTrue(chinese.find_bands(mask, outlined=False)[1])

    def test_white_strokes_keep_numbers_and_reject_scenery(self):
        frame = engine.np.zeros((80, 320), "uint8")
        frame[20:28, 45:86] = 255
        frame[53:61, 40:91] = 255
        frame[36:44, 99:152] = 255
        frame[15:66, 122:130] = 255
        frame[:, 230:] = 255
        mask, boxes = chinese.bands(frame)
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0][0], 40)
        self.assertTrue(mask[22, 65] and mask[56, 65])
        self.assertFalse(mask[:, 230:].any())

    def test_chinese_ellipsis_needs_six_dots(self):
        ink = engine.np.zeros((50, 190), "uint8")
        self.assertEqual(chinese.ellipsis("000不睡觉。", ink), "000不睡觉。")
        for x in range(0, 108, 18):
            ink[20:29, x:x+9] = 255
        self.assertEqual(chinese.ellipsis("000不睡觉。", ink), "……不睡觉。")
        self.assertEqual(chinese.ellipsis("……·成都", ink), "……成都")
        self.assertEqual(chinese.ellipsis("……100元", ink), "……100元")
        self.assertEqual(chinese.ellipsis("100……", ink[:, ::-1]), "100……")

    def test_chinese_recheck_preserves_real_leading_strokes(self):
        ink = engine.np.zeros((40, 180), "uint8")
        ink[20:26, :39] = 255
        ink[3:38, 55:62] = 255
        scores = engine.np.full(4, .95)
        box = (0, 0, 180, 40)
        with patch.object(engine, "read_strip", return_value=("碗面！", scores[1:])) as raw:
            def check(text):
                return chinese.check_strokes(None, ink, box, ink, text, scores)[0]
            self.assertEqual(check("一碗面！"), "一碗面！")
            ink[:, :40] = 0
            ink[20:23, :20] = 255
            self.assertEqual(check("-碗面！"), "-碗面！")
            raw.assert_not_called()
            ink[21:23, :5] = 0
            for prefix in ("一", "-"):
                self.assertEqual(check(prefix + "碗面！"), "碗面！")
            self.assertEqual(raw.call_count, 4)

    def test_chinese_recheck_needs_noise_and_two_matching_views(self):
        ink = engine.np.zeros((40, 240), "uint8")
        ink[5:36, 30:220:5] = 255
        frame = ink.copy()
        high = engine.np.full(4, .98)
        def check(text, scores):
            return chinese.check_strokes(None, frame, (0, 0, 240, 40), ink, text, scores)[0]
        with patch.object(engine, "read_strip", return_value=("大家好！", high)) as raw:
            self.assertEqual(check("太家好！", high), "太家好！")
            raw.assert_not_called()
            frame[20:24, :] = 255
            self.assertEqual(check("太家好！", high), "大家好！")
            self.assertEqual(check("太，家好！", engine.np.array([.9,.6,.9,.9,.9])), "大家好！")
            self.assertEqual(check("太，家好！", engine.np.full(5, .95)), "太，家好！")
            raw.side_effect = [("大家好！", high), ("太家好！", high)]
            self.assertEqual(check("太家好！", high), "太家好！")
            raw.side_effect = None
            raw.return_value = ("大家好！", engine.np.array([.45,.99,.99,.99]))
            self.assertEqual(check("太家好！", high), "太家好！")
            raw.return_value = ("真大！", high[:3])
            low = engine.np.array([.97, .66, .98])
            self.assertEqual(check("真六！", low), "真六！")
            frame[:] = 180
            self.assertEqual(check("真六！", high[:3]), "真六！")
            self.assertEqual(check("真六！", low), "真大！")

    def test_chinese_compressed_ellipsis_still_needs_six_dots(self):
        frame = engine.np.zeros((60, 170), "uint8")
        for x in range(15, 55, 10):
            frame[10:50, x:x+5] = 255
        for x in range(65, 155, 15):
            frame[27:34, x:x+7] = 240 if x == 95 else 255
        box = (15, 10, 132, 40)
        with patch.object(engine, "read_strip", return_value=("好…", engine.np.array([.95, .91]))) as read:
            for level, expected in [(240, "好……"), (0, "好…")]:
                frame[27:34, 95:102] = level
                mask = chinese.white_strokes(frame)
                self.assertEqual(chinese.recognize(None, frame, mask, [box])[0], expected)
            frame[27:34, 95:102] = 240
            read.return_value = ("好…·", engine.np.array([.96, .93, .80]))
            self.assertEqual(chinese.recognize(None, frame, mask, [box])[0], "好……")

    def test_chinese_gap_reads_sparse_caption_with_real_model(self):
        model = chinese.model()
        if model is None:
            self.skipTest("Chinese PaddleOCR model not installed")
        # Disconnected strokes with dimmer punctuation, drawn without a font.
        frame = engine.np.zeros((68, 460), "uint8")
        for i, strokes in enumerate([(23,), (12, 37), (10, 24, 39)]):
            left = 23 + 132 * i
            for y in strokes:
                frame[y:y+6, left:left+38] = 255
            for x in range(left+44, left+134, 15):
                frame[23:30, x:x+7] = 242
        blank = engine.np.zeros_like(frame)
        for fps in (4, 8):
            reader = chinese.Reader(model, "chi_sim", fps=fps)
            step = engine.sample_step(fps)
            frames = [blank] + [frame]*(fps//2) + [blank]
            samples = list(reader.samples((i*step, f) for i, f in enumerate(frames)))
            self.assertEqual([ms for ms, _ in samples], list(range(0, len(frames)*step, step)))
            self.assertEqual([r[0] for _, r in samples], [""] + ["一……二……三……"]*(fps//2) + [""])

    def test_gap_recovery_requires_stability_and_confident_ink(self):
        frame = engine.np.zeros((70, 220), "uint8")
        frame[18:50, 40:48] = 255
        frame[18:50, 100:108] = 255
        blank = engine.np.zeros_like(frame)
        shifted = engine.np.roll(frame, 20, axis=1)
        reader = chinese.Reader(None, "chi_sim", fps=8)
        step = engine.sample_step(8)
        # Simulate an empty first pass, with a short flash and moving scenery.
        frames = [frame]*3 + [blank] + [frame, shifted]*4 + [blank] + [frame]*5
        with patch.object(reader, "read", return_value=("", 0, None)), patch.object(
            chinese, "read_strokes", return_value=("字幕", engine.np.array([.99, .96]))
        ) as retry:
            result = list(reader.samples((i*step, f) for i, f in enumerate(frames)))
            retry.assert_called_once()
            self.assertEqual([r[0] for _, r in result], [""]*13 + ["字幕"]*5)
        with patch.object(chinese, "read_strokes", return_value=("字幕", engine.np.array([.52, .99]))):
            self.assertEqual(chinese.read_gap(None, chinese.gap_mask(frame)), ("", 0))
        with patch.object(reader, "read", return_value=("原文", 99, frame)), patch.object(
            chinese, "gap_mask"
        ) as fallback:
            list(reader.samples((i*step, frame) for i in range(5)))
            fallback.assert_not_called()

    def test_chinese_fades_and_script(self):
        ink = engine.np.zeros((50, 140), "uint8")
        ink[5:45, 10:100] = 255
        partial = ink.copy()
        partial[:, :70] = 0
        full = ("二十块。", 99, ink)
        fade = ("块。", 88, partial)
        blank = ("", 0, None)
        self.assertIs(chinese.stabilize(full, fade, blank), full)
        self.assertIs(chinese.stabilize(blank, fade, full), full)
        self.assertIs(chinese.stabilize(full, fade, fade), fade)
        other = ("会！", 90, engine.np.roll(partial, 40, axis=1))
        self.assertIs(chinese.stabilize(full, other, blank), other)
        with patch.object(chinese, "bands", return_value=(ink, [(0, 0, 140, 50)])), \
             patch.object(chinese, "recognize", return_value=("熊貓", 95)):
            for lang, expected in [("chi_sim", "熊猫"), ("chi_tra", "熊貓")]:
                reader = chinese.Reader(None, lang)
                self.assertEqual(reader.read(0, ink)[0], expected)

    def test_chinese_bands_and_voting(self):
        frame = engine.np.zeros((110, 420), dtype="uint8")
        for x in range(40, 366, 8):
            frame[4:16, x:x+3] = 245
            frame[30:60, x:x+4] = 245
            frame[73:103, x:x+4] = 245
        _, boxes = chinese.bands(frame)
        self.assertEqual([(y, h) for _, y, _, h in boxes], [(30, 30), (73, 30)])
        self.assertEqual(chinese.bands(frame * 0)[1], [])
        self.assertEqual(chinese.tidy("今 天 ,好 吗 ?"), "今天，好吗？")
        self.assertEqual(chinese.tidy("價 格 3.50 元"), "價格 3.50 元")
        from grouping import CaptionGroup
        group = CaptionGroup(None)
        mask = engine.np.full((32, 310), 255, "uint8")
        for n, text in enumerate(["你准备好了吗3", "你准备好了吗？", "你准备好了吗？"]):
            self.assertIsNone(group.observe(n*125, (n+1)*125, (text, text, 90), mask))
        self.assertEqual(group.cue["text"], "你准备好了吗？")

    def test_chinese_local_engine_selection(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(studio,"DATA",Path(tmp)):
            studio.initialize()
            path = make_clip(Path(tmp), "chi_sim", ["我们学习中文"], [1])
            ident = studio.import_video(path)
            http = studio.app.test_client()
            headers = {"Host": "127.0.0.1", "X-Frameletter": "1"}
            cfg = dict(region=[0,.65,1,.34], lang="chi_sim", budget=1)
            for mode in ("local", "tesseract"):
                with patch.object(chinese,"model",return_value=None), patch.object(engine,"gemini") as cloud:
                    response = http.post(f"/api/jobs/{ident}/start", headers=headers,
                                         json=dict(cfg,mode=mode,rerun=True))
                    self.assertEqual(response.status_code, 200)
                    info = response.json["job"]
                    self.assertEqual(info["local_reader"], "Tesseract")
                    for _ in range(200):
                        if studio.current is None:
                            break
                        time.sleep(.05)
                    self.assertIsNone(studio.current)
                    cloud.assert_not_called()
                    with studio.db() as c:
                        self.assertEqual(studio.job(c,info["id"])["state"],"complete")

    def test_duplicate_cleanup(self):
        def line(start, end, text, reviewed=0):
            return dict(start=start, end=end, text=text, reviewed=reviewed, score=90)

        rows = [
            line(0, 125, "玉帝 是天上的大王 。"),
            line(125, 750, "玉帝是天上的大王。", 1),
            line(750, 1000, "“玉帝是天上的大王。"),
            line(1600, 2200, "玉帝是天上的大王。"),
            line(2200, 2300, "不！"),
            line(2300, 3000, "Room 14"),
            line(3000, 3800, "Room 15"),
            line(3800, 4000, "One more!"),
            line(4000, 4500, "One more."),
        ]
        result = cleanup.consolidate(rows, self.fail, lambda: False)
        self.assertEqual(result, [line(0,1000,rows[1]["text"],1), *rows[3:7], rows[8] | {"start":3800}])
        self.assertIsNone(cleanup.consolidate(rows, self.fail, lambda: True))
        self.assertNotEqual(cleanup.comparison_key("no way"), cleanup.comparison_key("noway"))
        self.assertNotEqual(cleanup.comparison_key("1.4"), cleanup.comparison_key("14"))
        self.assertNotEqual(cleanup.comparison_key("မ"), cleanup.comparison_key("မိ"))

    def test_near_duplicates_need_visual_evidence(self):
        image = engine.np.zeros((60, 300), dtype="uint8")
        image[10:45, 25:245:5] = 255
        different = engine.np.roll(image, 2, axis=1)
        rows = [dict(start=0,end=1000,text="小一点儿！",reviewed=0,score=90),
                dict(start=1000,end=2000,text="再小一点儿！",reviewed=1,score=75),
                dict(start=2000,end=2125,text="再小去点儿！",reviewed=0,score=84)]
        result = cleanup.consolidate(rows, lambda ms: image if ms<1000 else different, lambda: False)
        self.assertEqual(result, [rows[0],rows[1] | {"end":2125}])
        blank = engine.np.zeros_like(image)
        self.assertEqual(cleanup.consolidate(rows, lambda _:blank, lambda:False), rows)

    def test_gemini_error_classification(self):
        def failure(code, details, headers=None):
            body = json.dumps({"error": {"details": details, "message": "private"}})
            return HTTPError("", code, "private", headers or {}, io.BytesIO(body.encode()))

        for code in (500, 503):
            self.assertEqual(gemini_retry.next_retry(failure(code, []), 0)[1], 5)
        rate = failure(429, [{"retryDelay": "23.1s"}], {"Retry-After": "10"})
        self.assertEqual(gemini_retry.next_retry(rate, 0), ("Rate limit", 24))
        self.assertEqual(gemini_retry.next_retry(failure(429, [], {"Retry-After": "17"}), 0)[1], 17)
        self.assertEqual(gemini_retry.next_retry(URLError("private"), 1)[1], 15)
        self.assertEqual(gemini_retry.next_retry(ValueError("private"), 2)[1], 30)
        for exc, reason in [
            (failure(429, [{"violations": [{"quotaId": "RequestsPerDayPerProject"}]}]), "daily"),
            (failure(400, [{"reason": "API_KEY_INVALID"}]), "API key"),
            (failure(403, []), "permissions"),
        ]:
            with self.assertRaisesRegex(gemini_retry.PauseGemini, reason) as raised:
                gemini_retry.next_retry(exc, 0)
            self.assertNotIn("private", str(raised.exception))

    def test_retry_progress_counts_and_interrupt(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(studio, "DATA", Path(tmp)):
            studio.initialize()
            studio.cancel.clear()
            with studio.db() as c:
                c.execute("INSERT INTO jobs(id,state,mode) VALUES('test','running','gemini')")
                job = studio.job(c, "test")

            def current():
                with studio.db() as c:
                    return studio.public(studio.job(c, "test"))

            waits = []
            def observe(seconds):
                waits.append(seconds)
                status = current()
                self.assertEqual(status["retry"]["attempt"], len(waits))
                self.assertAlmostEqual(status["retry"]["until"]/1000-time.time(), seconds, delta=1)
                self.assertNotIn("private", json.dumps(status))

            with patch.object(studio.cancel, "wait", side_effect=observe):
                send = Mock(side_effect=TimeoutError("private"))
                with self.assertRaisesRegex(studio.PauseGemini, "4 retries"):
                    studio.provider_call(job, send)
                self.assertEqual(waits, [5, 15, 30, 60])
                self.assertEqual(send.call_count, 5)
                self.assertIsNone(current()["retry"])
                self.assertEqual((current()["calls"], current()["retries"]), (5, 4))
                waits.clear()
                send = Mock(side_effect=[ValueError("private"), "ok"])
                self.assertEqual(studio.provider_call(job, send), "ok")
                self.assertEqual(waits, [5])
                self.assertEqual((current()["calls"], current()["retries"]), (7, 5))
            with patch.object(studio.cancel, "wait", side_effect=lambda _: studio.cancel.set()):
                try:
                    with self.assertRaises(studio.PauseGemini):
                        studio.provider_call(job, Mock(side_effect=TimeoutError()))
                    self.assertIsNone(current()["retry"])
                    self.assertEqual(current()["calls"], 8)
                finally:
                    studio.cancel.clear()

    def test_review_batch_settings(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(studio, "DATA", Path(tmp)):
            with studio.db() as c:
                c.execute("CREATE TABLE settings(id INTEGER PRIMARY KEY,secret BLOB,model TEXT)")
                c.execute("INSERT INTO settings VALUES(1,NULL,'gemini-test')")
            studio.initialize()
            http = studio.app.test_client()
            headers = {"Host": "127.0.0.1", "X-Frameletter": "1"}
            initial = http.get("/api/settings", headers=headers).json
            self.assertEqual((initial["batch_size"],initial["codex_batch_size"],initial["codex_parallel"]), (10,30,4))
            for size in [0, 41, True, "2", 2.5, None]:
                for field in ("batch_size","codex_batch_size","codex_parallel","agy_batch_size","agy_parallel","agy_crop_workers","codex_crop_workers"):
                    response = http.post("/api/settings", headers=headers, json={field:size})
                    self.assertEqual(response.status_code, 400)
            for size in [1, 30, 7]:
                data = dict(model="gemini-test", batch_size=size, key="test-only" if size==1 else "")
                response = http.post("/api/settings", headers=headers, json=data)
                self.assertEqual(response.json, dict(configured=True, model="gemini-test", batch_size=size, fps=4,
                                                     device="auto", workers=0, detect_changes=True, ocr_batch_size=8,
                                                     codex_batch_size=30, codex_parallel=4,
                                                     codex_effort="low", codex_combine=True, codex_prefetch=True,
                                                     codex_crop_workers=4, agy_batch_size=30, agy_parallel=4,
                                                     agy_effort="low", agy_combine=True, agy_prefetch=True,
                                                     agy_crop_workers=4, agy_model="gemini-4-hydrogen",
                                                     codex_model=studio.DEFAULT_CODEX_MODEL, review_provider="gemini",
                                                     **studio.smart.DEFAULTS))
            http.post("/api/settings", headers=headers, json=dict(codex_batch_size=14,codex_parallel=1))
            self.assertEqual(http.post("/api/settings", headers=headers, json={"fps":8}).json["fps"], 8)
            studio.initialize()
            self.assertEqual(studio.settings(), ("test-only", "gemini-test", 7))
            saved = http.get("/api/settings", headers=headers).json
            self.assertEqual((saved["codex_batch_size"],saved["codex_parallel"]), (14,1))

    def test_cli_profiles_and_image_layout(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(studio, "DATA", Path(tmp)):
            studio.initialize()
            http = studio.app.test_client()
            headers = {"Host": "127.0.0.1", "X-Frameletter": "1"}
            def save(**data):
                return http.post("/api/settings", headers=headers, json=data)
            for invalid in (dict(agy_model="bad"), dict(agy_effort="ultra"), dict(codex_effort="bad"),
                            dict(agy_parallel=5), dict(codex_parallel=5), dict(agy_combine=1),
                            dict(agy_prefetch="true"), dict(codex_crop_workers=5), dict(batch_size=31)):
                self.assertEqual(save(**invalid).status_code, 400)
            saved = save(agy_model="gemini-4-neon", agy_effort="xhigh", codex_model="gpt-6-luna",
                         codex_combine=False, agy_prefetch=False, codex_batch_size=40).json
            studio.initialize()
            self.assertEqual(saved, http.get("/api/settings", headers=headers).json)
            with patch.object(studio.agy_review, "check_login", side_effect=RuntimeError("private")):
                response = http.post("/api/agy/check", headers=headers, json={})
                self.assertEqual(response.status_code, 400)
                self.assertNotIn(b"private", response.data)

        frames = [engine.np.full((88,1100), i, dtype="uint8") for i in range(40)]
        prompt, sheet = studio.profiles.prepare(frames, "eng", True)
        self.assertIn("40 numbered", prompt)
        self.assertEqual(len(sheet), 1)
        self.assertEqual(sheet[0][1].size, (1172,3680))
        self.assertEqual([sheet[0][1].getpixel((80,i*92)) for i in range(40)], list(range(40)))
        client = Mock(combine=False)
        client.run.return_value = '```json\n{"lines":[{"id":2,"text":"NONE"},{"id":1,"text":"Hi"}]}\n```'
        self.assertEqual(studio.agy_review.review_batch(frames[:2],"eng","test",None,client), ["Hi",""])
        self.assertEqual(len(client.run.call_args.args[1]), 5)

    def test_agy_checkpoint_and_approval(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(studio, "DATA", Path(tmp)), \
             patch.object(studio.agy_review, "command", return_value=["agy.exe"]), \
             patch.object(codex_review, "review_batch") as codex, patch.object(engine, "gemini_batch") as gemini:
            studio.initialize()
            http = studio.app.test_client()
            headers = {"Host": "127.0.0.1", "X-Frameletter": "1"}
            def post(route, **data):
                return http.post("/api/"+route, headers=headers, json=data)
            def wait(ident):
                for _ in range(300):
                    if studio.current is None:
                        with studio.db() as c:
                            return studio.public(studio.job(c, ident))
                    time.sleep(.02)
                self.fail("AGY review did not finish")
            source = studio.import_video(make_clip(Path(tmp), "eng", ["First", "Last"], [1,1]))
            with studio.db() as c:
                c.execute("UPDATE jobs SET state='complete' WHERE id=?", (source,))
                for i, text in enumerate(["First","Last"]):
                    studio.insert_cue(c, source, dict(start=i*1000,end=(i+1)*1000,text=text,original=text,score=70))
            post("settings",review_provider="agy",agy_parallel=1,agy_batch_size=1,agy_prefetch=False)
            route = f"jobs/{source}/review"
            self.assertEqual(post(route,provider="agy",scope="low",count=2,agy_combine=False).status_code,400)
            with patch.object(studio.agy_review, "review_batch", side_effect=[
                    ["Better"], codex_review.CodexError("Paused"), ["Last"]]) as send:
                ident = post(route,provider="agy",scope="low",count=2).json["job"]["id"]
                paused = wait(ident)
                self.assertEqual((paused["state"],paused["review"]["done"]), ("paused",1))
                post("settings",review_provider="codex",agy_model="gemini-4-neon",agy_effort="medium",agy_combine=False)
                self.assertEqual(post(f"jobs/{ident}/review",resume=True,provider="agy").status_code,200)
                final = wait(ident)
                self.assertEqual((final["state"],final["calls"],final["review"]["provider"]), ("complete",3,"agy"))
                self.assertEqual(send.call_args.args[2],"gemini-4-hydrogen")
                self.assertEqual(send.call_args.args[4].effort,"low")
                self.assertFalse(send.call_args.args[4].combine)
            codex.assert_not_called()
            gemini.assert_not_called()
            with studio.db() as c:
                row = c.execute("SELECT text,draft FROM cues WHERE job=? ORDER BY start",(ident,)).fetchone()
                self.assertEqual(tuple(row),("First","Better"))
            self.assertNotIn(b"Better",http.get(f"/api/jobs/{ident}/export/srt",headers=headers).data)

    def test_codex_review_no_gemini_key_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(studio, "DATA", Path(tmp)), \
             patch.object(codex_review, "command", return_value=["codex"]), \
             patch.object(engine, "gemini_batch") as google, patch.dict(os.environ, {"GEMINI_API_KEY": ""}):
            studio.initialize()
            http = studio.app.test_client()
            headers = {"Host": "127.0.0.1", "X-Frameletter": "1"}
            def post(path, **data):
                return http.post("/api/"+path, headers=headers, json=data)

            def finish(ident):
                for _ in range(250):
                    if studio.current is None:
                        break
                    time.sleep(.02)
                with studio.db() as c:
                    return studio.job(c, ident)

            for bad in [dict(review_provider="unknown"),dict(codex_model="--help"),dict(codex_model="a b")]:
                self.assertEqual(post("settings", **bad).status_code, 400)
            options = post("settings", review_provider="codex", codex_model="vision-test",
                           codex_batch_size=1, codex_parallel=1).json
            self.assertFalse(options["configured"])
            self.assertEqual(options["review_provider"], "codex")
            with patch.object(codex_review, "check_login", side_effect=RuntimeError("private")):
                self.assertNotIn(b"private", post("codex/check").data)
            path = make_clip(Path(tmp), "eng", ["Good", "Bad", "More"], [1,1,1])
            source = studio.import_video(path)
            with studio.db() as c:
                c.execute("UPDATE jobs SET state='complete' WHERE id=?", (source,))
                for i, text in enumerate(["Good", "Bad", "More"]):
                    studio.insert_cue(c, source, dict(start=1000*i, end=1000*i+1000, text=text,
                                                      original=text, score=95 if i==0 else 70))
            route = f"jobs/{source}/review"
            self.assertEqual(post(route, provider="other", scope="low", count=2).status_code, 400)
            self.assertEqual(post(route, provider="codex", scope="low", count=2, codex_model="changed").status_code, 400)
            failure = codex_review.provider_error({"message": json.dumps({"error": {
                "code":"model_not_found", "message":"private provider details"}})})
            with patch.object(codex_review, "review_batch", side_effect=failure):
                ident = post(route, provider="codex", scope="low", count=2).json["job"]["id"]
                paused = finish(ident)
                self.assertEqual((paused["state"],paused["calls"],paused["retries"]), ("paused",1,0))
                self.assertIn("Codex model ID", paused["notice"])
                self.assertNotIn("private", paused["notice"])
                self.assertEqual(json.loads(paused["review"])["done"], 0)
            route = f"jobs/{ident}/review"
            self.assertEqual(post("settings", codex_model="working-model").status_code, 200)
            self.assertEqual(post(route, resume=True, provider="codex", codex_model="vision-test").status_code, 400)
            with patch.object(studio, "settings", side_effect=AssertionError("Unexpected Gemini access")), \
                 patch.object(codex_review, "review_batch", side_effect=[
                     ["Corrected"], codex_review.CodexError("Check Codex login."), ["More"]
                 ]) as cli:
                resumed = post(route, resume=True, provider="codex", codex_model="working-model").json["job"]
                self.assertEqual(resumed["id"], ident)
                self.assertEqual(resumed["review"]["model"], "working-model")
                paused = finish(ident)
                self.assertEqual(paused["state"], "paused")
                self.assertEqual(json.loads(paused["review"])["done"], 1)
                with studio.db() as c:
                    c.execute("UPDATE settings SET codex_model='other-model',review_provider='gemini'")
                route = f"jobs/{ident}/review"
                self.assertEqual(post(route, resume=True, provider="gemini").status_code, 400)
                self.assertEqual(post(route, resume=True, provider="codex").status_code, 200)
                final = finish(ident)
                self.assertEqual((final["state"],final["calls"]), ("complete",4))
                self.assertEqual([call.args[2] for call in cli.call_args_list], ["working-model"]*3)
            google.assert_not_called()
            rows = http.get(f"/api/jobs/{ident}/cues", headers=headers).json
            self.assertEqual([r["text"] for r in rows], ["Good","Bad","More"])
            self.assertEqual([r["draft"] for r in rows], [None,"Corrected",None])
            self.assertNotIn(b"Corrected",http.get(f"/api/jobs/{ident}/export/srt", headers=headers).data)

    def test_codex_parallel_checkpoint_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(studio, "DATA", Path(tmp)), \
             patch.object(studio, "source"), patch.object(engine, "review_crop", side_effect=lambda job, ms: ms):
            studio.initialize()
            studio.cancel.clear()
            self.addCleanup(studio.cancel.clear)
            progress = dict(scope="all", total=80, done=0, provider="codex", changed=0, removed=0, scan_gaps=True)
            with studio.db() as c:
                c.execute("""INSERT INTO jobs(id,state,lang,duration,model,review)
                             VALUES('test','running','eng',81000,'test',?)""", (json.dumps(progress),))
                for i in range(80):
                    studio.insert_cue(c, "test", dict(start=i*1000,end=i*1000+800,text="Old",original="Old",score=90))
                job = studio.job(c, "test")

            scanning = threading.Event()
            both = threading.Barrier(2, timeout=5)
            def scan(job, gaps, cancelled, checkpoint):
                scanning.set()
                checkpoint(40000)
                return []

            def interrupt(images, lang, model, cancel, client):
                if images[0] == 40400:
                    # Only the second batch completed. Interrupt the first and third.
                    cancel.set()
                    raise codex_review.CodexError("Paused")
                both.wait()
                if images[0] == 400:
                    self.assertTrue(scanning.wait(5))
                    self.assertTrue(cancel.wait(5))
                    raise codex_review.CodexError("Paused")
                return [str(ms) for ms in images]

            with patch.object(english_gaps,"candidates",side_effect=scan), \
                 patch.object(codex_review,"review_batch",side_effect=interrupt) as api:
                studio.review_lines(job, None, progress, 20)
                self.assertEqual(api.call_count, 3)
                self.assertEqual(len({call.args[4] for call in api.call_args_list}), 2)
            with studio.db() as c:
                job = studio.job(c,"test")
                saved = json.loads(job["review"])
                self.assertEqual((job["state"],job["calls"],saved["done"],saved["gap_total"]), ("paused",3,20,0))
                self.assertEqual([r[0] for r in c.execute("SELECT start FROM cues WHERE reviewed=1 ORDER BY start")],
                                 list(range(20000,40000,1000)))
            studio.cancel.clear()
            with patch.object(english_gaps, "candidates", side_effect=AssertionError("Rescanned")), \
                 patch.object(codex_review, "review_batch", side_effect=lambda images,*args:[str(ms) for ms in images]):
                studio.review_lines(job, None, saved, 20)
            with studio.db() as c:
                info = studio.job(c,"test")
                self.assertEqual((info["state"],info["calls"],saved["done"]),("complete",6,80))
                rows = c.execute("SELECT text,draft FROM cues ORDER BY start").fetchall()
                self.assertEqual([tuple(r) for r in rows],[("Old",str(i*1000+400)) for i in range(80)])

    def test_codex_reuse_session_and_replace_after_failure(self):
        with patch.object(codex_review,"session") as session:
            rpc = session.return_value.__enter__.return_value
            rpc.proc.poll.return_value = None
            client = codex_review.ReviewSession()
            cancel = threading.Event()
            with client.connect(cancel) as first:
                first.deadline = 0
            with self.assertRaises(TimeoutError):
                with client.connect(cancel) as second:
                    self.assertIs(first,second)
                    self.assertGreater(second.deadline,time.monotonic())
                    self.assertEqual(session.call_count,1)
                    raise TimeoutError()
            with client.connect(cancel):
                self.assertEqual(session.call_count,2)
            client.close()
            self.assertEqual(session.return_value.__exit__.call_count,2)

    def test_english_gap_intervals(self):
        rows = [dict(start=a, end=b) for a,b in [(0,500),(900,1300),(950,1100),
                                                   (1400,1500),(1600,1900),(2600,3000)]]
        self.assertEqual(list(english_gaps.uncovered(rows, 600, 2400)), [(600,900),(1900,2400)])
        self.assertEqual(list(english_gaps.uncovered(rows, 300, 1000)), [(500,900)])
        self.assertEqual(list(english_gaps.uncovered([], 500, 600)), [])

    def test_codex_gap_review_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(studio, "DATA", Path(tmp)), \
             patch.object(codex_review, "command", return_value=["codex"]):
            studio.initialize()
            path = make_clip(Path(tmp), "eng",
                             ["Outside", "First", "", "Yes.", "", "No!", "", "Last", "Outside"],
                             [1, 1, .3, .2, .5, .2, .3, 1, 1], fps=30)
            source = studio.import_video(path)
            with studio.db() as c:
                c.execute("UPDATE jobs SET state='complete',ocr_start=1000,ocr_end=4500 WHERE id=?", (source,))
                for start,text in [(1000,"First"),(3500,"Last")]:
                    studio.insert_cue(c,source,dict(start=start,end=start+1000,text=text,original=text,score=99))
            client = studio.app.test_client()
            headers = {"Host":"127.0.0.1","X-Frameletter":"1"}
            def post(route, **data):
                return client.post("/api/"+route, headers=headers, json=data)
            def wait(ident):
                for _ in range(500):
                    if studio.current is None:
                        with studio.db() as c:
                            return studio.public(studio.job(c, ident))
                    time.sleep(.02)
                self.fail("Review did not finish")
            post("settings", codex_batch_size=1, codex_parallel=1)
            with patch.object(codex_review, "review_batch", side_effect=[
                    ["First"], ["Last"], ["Yes."], codex_review.CodexError("Paused"), ["No!"]
            ]) as send:
                ident = post(f"jobs/{source}/review", scope="all", count=2, provider="codex").json["job"]["id"]
                info = wait(ident)
                self.assertEqual(info["state"], "paused")
                self.assertNotIn("gap_ranges", info["review"])
                self.assertEqual((info["review"]["gap_total"],info["review"]["gap_done"]), (2,1))
                route = f"jobs/{ident}/"
                with patch.object(english_gaps, "candidates", side_effect=AssertionError("Rescanned")):
                    self.assertEqual(post(route+"review", resume=True).status_code, 200)
                    info = wait(ident)
                self.assertEqual((info["state"],info["calls"],send.call_count), ("complete",5,5))
                self.assertEqual(info["review"]["added"], 2)
            def export():
                return client.get("/api/"+route+"export/srt",headers=headers).data
            drafts = [r for r in client.get("/api/"+route+"cues",headers=headers).json if r["proposal"]]
            self.assertEqual([(r["start"],r["end"],r["draft"]) for r in drafts],
                             [(2300,2500,"Yes."),(3000,3200,"No!")])
            self.assertNotIn(b"Yes.",export())
            for row,choice in zip(drafts, ("approve","keep")):
                self.assertEqual(post(route+"suggestions", proposal=row["proposal"],choice=choice).status_code,200)
            self.assertIn(b"Yes.",export())
            self.assertNotIn(b"No!",export())
            self.assertNotIn(b"Yes.",client.get(f"/api/jobs/{source}/export/srt",headers=headers).data)
            with patch.object(codex_review, "review_batch", return_value=["First","Last"]) as send:
                post("settings", codex_batch_size=10)
                copy = post(f"jobs/{source}/review", scope="all", count=2, provider="codex",scan_gaps=False)
                self.assertNotIn("scan_gaps",wait(copy.json["job"]["id"])["review"])
                self.assertEqual(send.call_count, 1)

    def test_numbered_gemini_images(self):
        crops = [engine.np.zeros((30, 100), dtype="uint8") for _ in range(2)]
        good = [{"id": 2, "text": "NONE"}, {"id": 1, "text": "你好"}]
        response = {"candidates": [{"content": {"parts": [{"text": json.dumps(good)}]}}]}
        with patch.object(engine.urllib.request, "urlopen", return_value=io.BytesIO(json.dumps(response).encode())) as send:
            self.assertEqual(engine.gemini_batch(crops, "chi_sim", "dummy", "gemini-test"), ["你好", ""])
            send.assert_called_once()
            payload = json.loads(send.call_args.args[0].data)
            self.assertEqual(sum("inline_data" in p for p in payload["contents"][0]["parts"]), 2)
            self.assertEqual(payload["generationConfig"]["responseMimeType"], "application/json")
        for bad in [good[:1], [good[0], good[0]], [good[0], {"id": 3, "text": "x"}],
                    [good[0], {"id": 1, "text": ""}]]:
            with patch.object(engine, "gemini_request", return_value=json.dumps(bad)):
                with self.assertRaises(ValueError):
                    engine.gemini_batch(crops, "eng", "dummy", "gemini-test")

    def test_default_review_456_lines(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(studio, "DATA", Path(tmp)):
            studio.initialize()
            path = make_clip(Path(tmp), "eng", ["Example"], [1])
            ident = studio.import_video(path)
            with studio.db() as c:
                j = studio.job(c, ident)
                for i in range(456):
                    studio.insert_cue(c, ident, dict(start=i, end=i+1, score=20, original="x", text="x"))
            studio.cancel.clear()
            progress = dict(scope="low", total=456, done=0, changed=0, removed=0)
            with patch.object(engine, "review_crop", return_value=None), patch.object(
                engine, "gemini_batch", side_effect=lambda crops,*args: ["y"]*len(crops)
            ) as api:
                studio.review_lines(j, "dummy", progress, studio.settings()[2])
                self.assertEqual([len(call.args[0]) for call in api.call_args_list], [10]*45+[6])
                self.assertEqual(progress["done"], 456)
                self.assertEqual(progress["merged"], 455)
                with studio.db() as c:
                    self.assertEqual(studio.job(c, ident)["calls"], 46)
                    proposed = c.execute("SELECT id,proposal,draft,text FROM cues ORDER BY start").fetchall()
                    self.assertEqual(len(proposed), 456)
                    self.assertTrue(all((r["proposal"], r["draft"], r["text"]) ==
                                        (proposed[0]["id"], "y", "x") for r in proposed))
                result = studio.app.test_client().post(
                    f"/api/jobs/{ident}/suggestions", headers={"Host":"127.0.0.1","X-Frameletter":"1"},
                    json=dict(proposal=proposed[0]["id"], choice="approve"))
                self.assertEqual(result.status_code, 200)
                with studio.db() as c:
                    self.assertEqual([tuple(r) for r in c.execute("SELECT start,end,text FROM cues")],
                                     [(0,456,"y")])

    def test_review_saved_lines(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            studio, "DATA", Path(tmp)
        ), patch.object(studio, "settings", return_value=("dummy", "gemini-test", 1)):
            studio.initialize()
            path = make_clip(Path(tmp), "eng", ["Bad", "Good", "Noise"], [1, 1, 1])
            source = studio.import_video(path)
            with studio.db() as c:
                c.execute("UPDATE jobs SET state='complete' WHERE id=?", (source,))
                for i, score in enumerate([79, 80, 0]):
                    studio.insert_cue(c, source, dict(start=i*1000, end=(i+1)*1000,
                        text=["Bad", "Good", "Noise"][i], original="Local", score=score))
            http = studio.app.test_client()
            headers = {"Host": "127.0.0.1", "X-Frameletter": "1"}

            def post(ident, **data):
                return http.post(f"/api/jobs/{ident}/review", json=data, headers=headers)

            def rows(ident):
                return http.get(f"/api/jobs/{ident}/cues", headers=headers).json

            def decide(ident, proposal, choice):
                return http.post(f"/api/jobs/{ident}/suggestions", headers=headers,
                                 json=dict(proposal=proposal, choice=choice))

            def check(ident, state):
                for _ in range(500):
                    if studio.current is None:
                        break
                    time.sleep(.02)
                with studio.db() as c:
                    info = studio.public(studio.job(c, ident))
                self.assertEqual(info["state"], state)
                return info

            before = rows(source)
            self.assertEqual(post(source, scope="low", count=3).status_code, 400)
            with patch.object(studio, "settings", return_value=("", "gemini-test", 1)):
                self.assertEqual(post(source, scope="all", count=3).status_code, 400)
            with patch.object(engine, "gemini_batch", side_effect=[
                ["Fixed"], HTTPError("", 403, "private", {}, io.BytesIO(b"{}")), [""]
            ]) as api:
                copy = post(source, scope="low", count=2).json["job"]["id"]
                info = check(copy, "paused")
                self.assertNotIn("private", info["notice"])
                self.assertEqual((info["calls"], info["retries"]), (2, 0))
                self.assertEqual(info["review"]["done"], 1)
                self.assertEqual(rows(copy)[0]["text"], "Bad")
                self.assertEqual(decide(copy, rows(copy)[0]["id"], "approve").status_code, 400)
                self.assertEqual(rows(copy)[2]["text"], "Noise")
                self.assertEqual(post(copy, resume=True).status_code, 200)
                info = check(copy, "complete")
                self.assertEqual(info["review"], dict(scope="low", total=2, done=2, changed=1,
                                                       removed=1, merged=0, approved=0, kept=0))
                self.assertEqual(api.call_count, 3)
                self.assertLess(api.call_args.args[0][0].shape[0], 180)
                studio.initialize()
                saved = rows(copy)
                self.assertEqual([r["text"] for r in saved], ["Bad","Good","Noise"])
                self.assertEqual([r["draft"] for r in saved], ["Fixed",None,""])
                for fmt in ("srt","txt"):
                    export = http.get(f"/api/jobs/{copy}/export/{fmt}", headers=headers).data
                    self.assertIn(b"Noise", export)
                    self.assertIn(b"Bad", export)
                    self.assertNotIn(b"Fixed", export)
                self.assertEqual(post(copy, scope="all", count=3).status_code, 400)
                self.assertEqual(decide(source, saved[0]["proposal"], "approve").status_code, 400)
                self.assertEqual(decide(copy, saved[0]["proposal"], "approve").status_code, 200)
                self.assertEqual(decide(copy, saved[0]["proposal"], "keep").status_code, 400)
                self.assertEqual([r["text"] for r in rows(copy)], ["Fixed","Good","Noise"])
                self.assertEqual(decide(copy, saved[2]["proposal"], "approve").status_code, 200)
                self.assertEqual([r["text"] for r in rows(copy)], ["Fixed", "Good"])
                self.assertEqual(rows(copy)[0]["original"], "Local")
                self.assertEqual(post(copy, scope="low", count=0).status_code, 400)
            with patch.object(studio, "settings", return_value=("dummy", "gemini-test", 2)), patch.object(
                engine, "gemini_batch", side_effect=[["One", "Two"], ["Three"]]
            ) as api:
                self.assertEqual(post(source, scope="all", count=3, batch_size=10).status_code, 400)
                copy = post(source, scope="all", count=3).json["job"]["id"]
                check(copy, "complete")
                self.assertEqual(api.call_count, 2)
                proposed = rows(copy)
                self.assertEqual([r["draft"] for r in proposed], ["One", "Two", "Three"])
                self.assertEqual(decide(copy, proposed[0]["proposal"], "keep").status_code, 200)
                self.assertEqual([r["text"] for r in rows(copy)], ["Bad", "Good", "Noise"])
                self.assertIsNone(rows(copy)[0]["draft"])
                self.assertEqual([r["start"] for r in rows(copy)], [0, 1000, 2000])
                self.assertEqual(rows(source), before)

    def test_v6_short_caption_inside_tall_region(self):
        mask = engine.np.zeros((200, 660), dtype="uint8")
        mask[85:115, 200:460] = 255
        mask[85:115, :40] = 255
        self.assertEqual(engine.caption_box(mask), (200, 85, 260, 30))
        with patch.object(engine, "english_model", return_value=object()), \
             patch.object(engine, "read_strip", return_value=("Short", engine.np.array([.99]))) as read:
            self.assertEqual(engine.read_english_lines(mask, mask), ("Short", 99))
            self.assertEqual(read.call_args.args[1].shape, (44, 280))
        self.assertIsNotNone(chinese.prepare_line(mask, mask, (200, 85, 260, 30), True))

    def test_v6_local_reader_labels(self):
        with patch.object(engine, "english_model", return_value=object()), \
             patch.object(chinese, "model", return_value=object()):
            page = studio.app.test_client().get("/", headers={"Host": "127.0.0.1"}).get_data(as_text=True)
            self.assertIn('data-english="PP-OCRv6 Small"', page)
            self.assertIn('data-chinese="PP-OCRv6 Medium"', page)
            old = dict(lang="chi_sim", state="complete", mode="local", model="ppocr-v5", review=None)
            self.assertEqual(studio.local_reader(old), "PP-OCRv5 Mobile")
            self.assertEqual(studio.local_reader(dict(old, state="ready")), "PP-OCRv6 Medium")

    def test_selective_english_rechecks(self):
        frame = engine.np.zeros((32, 120), dtype="uint8")
        mask = frame.copy()
        mask[5:25, 10:110] = 255
        with patch.object(engine, "english_model", return_value=object()), \
             patch.object(engine, "read_english_lines") as read, \
             patch.object(engine, "tesseract_read", return_value=("it lasts", 89)) as tess, \
             patch.object(engine.np, "percentile", side_effect=AssertionError("Unexpected thresholding")):
            self.assertEqual(engine.recognize(None, frame, None, "eng"), ("", 0))
            read.assert_not_called()
            for text, score, expected in [
                ("it lasts", 96, ("it lasts", 96)), ("faint", 55, ("faint", 55)),
                ("noise", 54, ("", 0)), ("it Iasts", 83, ("it Iasts", 83)),
            ]:
                read.return_value = text, score
                self.assertEqual(engine.recognize(None, frame, mask, "eng"), expected)
            tess.assert_not_called()
            read.return_value = "it Iasts", 84
            self.assertEqual(engine.recognize(None, frame, mask, "eng"), ("it lasts", 84))
            tess.assert_called_once_with(None, frame)
            tess.return_value = "it lasts longer", 99
            self.assertEqual(engine.recognize(None, frame, mask, "eng"), ("it Iasts", 84))
        with patch.object(engine, "english_model", return_value=None), \
             patch.object(engine, "tesseract_read", return_value=("English", 92)) as tess:
            self.assertEqual(engine.recognize(None, frame, mask, "eng"), ("English", 92))
            tess.assert_called_once_with(None, frame, mask, "eng")

    def test_caption_panel_empty_and_edge_runs(self):
        frame = engine.np.full((64, 320), 150, dtype="uint8")
        self.assertIsNone(engine.caption_panel(frame))
        frame[8:55, :] = 30
        self.assertIsNone(engine.caption_panel(frame))

    def test_plain_band_keeps_short_second_line_and_spaced_name(self):
        frame = engine.np.zeros((80, 820), "uint8")
        # The very short second row has less than 9% of the first row's
        # ink. The descender and the second row overlap vertically.
        for x in range(50, 771, 12):
            frame[10:31, x:x+4] = 255
        frame[30:39, 50:54] = 255
        for x in range(390, 435, 12):
            frame[37:58, x:x+4] = 255
        scores = engine.np.array([.99])
        with patch.object(engine, "english_model", return_value=object()), \
             patch.object(engine, "read_strip", side_effect=[("A long line", scores),
                                                             ("now.", scores)]) as read:
            text, _, _ = engine.local_read(None, frame, "eng")
        self.assertEqual(text, "A long line\nnow.")
        first, last = (call.args[1] for call in read.call_args_list)
        self.assertGreater(first.shape[1], 700)
        self.assertLess(last.shape[1], 70)

        frame.fill(0)
        for x in list(range(270, 390, 12)) + list(range(410, 555, 12)):
            frame[25:49, x:x+4] = 255
        _, strips = engine.plain_band_lines(frame)
        self.assertEqual(len(strips), 1)
        self.assertGreater(strips[0].shape[1], 270)
        frame[25:49, 5:10] = 255
        self.assertIsNone(engine.plain_band_lines(frame))
        self.assertIsNone(engine.plain_band_lines(frame * 0))

    def test_english_accents_need_corroboration(self):
        frame = engine.np.zeros((40, 160), "uint8")
        uncertain = ("café", engine.np.array([.99, .99, .99, .72]))
        plain = ("cafe", engine.np.full(4, .99))
        for second, expected in [(plain, "cafe"), (uncertain, "café"),
                                 (("care", plain[1]), "café")]:
            with patch.object(engine, "read_strip", side_effect=[uncertain, plain, second]):
                self.assertEqual(engine.english_strip(None, frame)[0], expected)
        with patch.object(engine, "read_strip", return_value=("José", plain[1])) as read:
            self.assertEqual(engine.english_strip(None, frame)[0], "José")
            read.assert_called_once()
        with patch.object(engine, "read_strip", return_value=uncertain) as read:
            legacy = engine.PaddleStrips(None, "test", [], legacy=True)
            self.assertEqual(engine.english_strip(legacy, frame)[0], "café")
            read.assert_called_once()

    def test_broken_panel_borders_and_separate_line_crops(self):
        frame = engine.np.full((108, 480), 220, "uint8")
        frame[8:100, 70:410] = 38
        # Dark scenery crosses both horizontal edges and obscures one side.
        for x in range(70, 410, 55):
            frame[:, x:x+16] = 15
        frame[:, 48:70] = 15
        self.assertIsNone(engine.dark_text_panel(frame))
        for x in range(88, 392, 14):
            frame[24:48, x:x+6] = 245
        for x in range(178, 302, 14):
            frame[58:82, x:x+6] = 245
        with patch.object(engine, "english_model", return_value=object()), \
             patch.object(engine, "outlined_letters", side_effect=AssertionError), \
             patch.object(engine, "read_strip", side_effect=[("First row", [.97]), ("Last", [.99])]) as read:
            text, score, mask = engine.local_read(None, frame, "eng")
        self.assertEqual((text, score), ("First row\nLast", 98))
        self.assertFalse(mask[:, :70].any())
        upper, lower = (call.args[1] for call in read.call_args_list)
        self.assertLess(lower.shape[1], upper.shape[1] / 2)
        self.assertTrue(all(crop[0].max() < 100 and crop[-1].max() < 100 for crop in (upper, lower)))
        # A bright icon breaking the upper margin must not make a partial
        # panel take precedence over the regular whole-line reader.
        frame[8:16, 352:362] = 180
        self.assertIsNone(engine.dark_text_panel(frame))

    def test_outlined_rows_preserve_word_edges_and_reject_scenery(self):
        # Thin borders on bright scenery. The final short word is separated
        # by a wide space. An isolated highlight isn't a third line.
        frame = engine.np.full((110, 420), 215, "uint8")
        for x, y in [(205, 6), (198, 34), (211, 34)] + [
            (x, 73) for x in [144, 158, 172, 186, 200, 214, 250, 264]
        ]:
            frame[y-2:y+24, x-2:x+8] = 30
            frame[y:y+22, x:x+6] = 250
        ink, boxes = engine.outlined_english(frame)
        self.assertEqual(boxes, [(198, 34, 19, 22), (144, 73, 126, 22)])
        self.assertFalse(ink[:30].any())
        self.assertTrue(ink[75, 269])
        self.assertFalse(ink[:, :100].any())

    def test_outlined_single_character_and_noise(self):
        frame = engine.np.full((80, 480), 55, "uint8")
        frame[:, 238:242] = 245
        self.assertIsNone(engine.outlined_english(frame))
        frame.fill(55)
        frame[30:52, 238:242] = 245
        self.assertEqual(engine.outlined_english(frame)[1], [(238, 30, 4, 22)])

    def test_overlapping_edge_stripes_are_not_an_extra_row(self):
        frame = engine.np.full((92, 600), 65, "uint8")
        for x in range(150, 450, 14):
            frame[10 if x == 150 else 18:36, x:x+5] = 250
            frame[51:69, x:x+5] = 250
        # Three bright slivers at the upper edge overlap the first line.
        for x in (269, 283, 297):
            frame[:19, x:x+4] = 250
        mask, boxes = engine.outlined_english(frame)
        self.assertEqual([y for _, y, _, _ in boxes], [10, 51])
        self.assertFalse(mask[:10].any())
        # A short real line at the edge that doesn't overlap should survive.
        frame[10:36] = 65
        for x in (269, 283, 297):
            frame[:19, x:x+4] = 250
        self.assertEqual(len(engine.outlined_english(frame)[1]), 2)

    def test_sparse_caption_survives_bright_specks(self):
        frame = engine.np.full((90, 800), 90, "uint8")
        frame[10:16, 232:235] = frame[20:26, 520:523] = 250
        frame[44:76, 375:385] = frame[54:76, 400:409] = 250
        self.assertEqual(engine.outlined_english(frame)[1], [(375, 44, 34, 32)])

    def test_outlined_glint_vs_vertical_digit(self):
        frame = engine.np.zeros((50, 90), "uint8")
        engine.cv2.line(frame, (36, 16), (53, 30), 255, 3)
        with patch.object(engine, "read_strip", return_value=("1", engine.np.array([.78]))):
            read = engine.read_outlined_english
            self.assertEqual(read(None, frame, frame, [(34, 14, 22, 19)]), ("", 0))
            frame[14:33, 45:48] = 255
            self.assertEqual(read(None, frame, frame, [(34, 14, 22, 19)]), ("1", 78))

    def test_single_marks_require_shape_evidence(self):
        mask = engine.np.zeros((22, 11), "uint8")
        engine.cv2.line(mask, (1, 0), (9, 21), 255, 2)
        self.assertTrue(engine.stray_english_mark("1", .82, mask, 5))
        self.assertTrue(engine.stray_english_mark(")", .8, mask, 32))
        for text in ("12", "1.", "I", "?", "A"):
            self.assertFalse(engine.stray_english_mark(text, .65, mask, 40))
        mask.fill(0)
        engine.cv2.ellipse(mask, (1, 11), (8, 10), 0, -90, 90, 255, 2)
        self.assertFalse(engine.stray_english_mark(")", .8, mask, 32))
        mask.fill(0)
        mask[:, 5:8] = mask[3:6, 2:7] = mask[20:, 1:11] = 255
        self.assertFalse(engine.stray_english_mark("1", .75, mask, 40))
        self.assertFalse(engine.stray_english_mark("1", .75, mask, 0))

    def test_english_accent_votes_keep_the_dominant_spelling(self):
        from grouping import CaptionGroup, accent_variant, same_letters
        self.assertFalse(accent_variant("Café", "Cafe"))
        self.assertFalse(accent_variant("Café number 1", "Cafe number 2"))
        self.assertFalse(accent_variant("Welcome to 北京", "Welcome to 東京"))
        primary = engine.np.zeros((40, 240), "uint8")
        primary[10:30, 5:235:2] = 255
        primary[:, 15:32] = 0
        other = primary.copy()
        primary[10:30, 20:25] = other[10:30, 23:28] = 255
        for text, alternate in (("and a useful test", "and à useful test"),
                                ("My name is José.", "My name is Jose.")):
            self.assertFalse(same_letters(primary, other, text, alternate))
            group = CaptionGroup(None, english=True)
            for i, reading in enumerate([text]*4 + [alternate]*2):
                if i == 4:
                    group = CaptionGroup(json.loads(json.dumps(group.checkpoint())), english=True)
                closed = group.observe(i*250, (i+1)*250, (reading, reading, 100),
                                       primary if i < 4 else other)
                self.assertIsNone(closed)
            self.assertEqual((group.cue["text"], group.cue["end"]), (text, 1500))
            self.assertIsNotNone(group.observe(1500, 1750, (alternate, alternate, 100), 255-primary))

    def test_chinese_row_and_dialogue_hyphens(self):
        mask = engine.np.zeros((60, 220), "uint8")
        mask[8:32, 10:210:6] = 255
        mask[19:21, 10:16] = 255
        scores = engine.np.full(12, .99)
        spoken = ("-Read-this.", scores, (10, 8, 200, 24))
        han = ("中文", scores, (84, 31, 50, 22))
        merged = ("Visit 北京", scores, (84, 31, 50, 22))
        def read(*lines):
            return [r[0] for r in engine.separate_english_lines(None, mask, mask, list(lines))]
        with patch.object(engine, "read_strip", return_value=("-Read this.", scores)) as check:
            self.assertEqual(read(han), ["中文"])
            self.assertEqual(read(spoken, merged), ["-Read-this.", "Visit 北京"])
            check.assert_not_called()
            self.assertEqual(read(spoken, han), ["-Read this."])
            self.assertEqual(check.call_count, 2)
        with patch.object(engine, "read_strip", side_effect=[("-Read this.", scores), spoken[:2]]):
            self.assertEqual(read(spoken, han), ["-Read-this."])
        mask[:, 92:106] = 0
        mask[20:22, 96:103] = 255
        with patch.object(engine, "read_strip", return_value=("-Read this.", scores)) as check:
            self.assertEqual(read(spoken, han), ["-Read-this."])
            check.assert_not_called()

    def test_bold_caption_uses_wider_outline(self):
        frame = engine.np.full((64, 400), 60, "uint8")
        for x in range(120, 280, 23):
            frame[14:42, x:x + 19] = 250
        ink, boxes = engine.outlined_english(frame)
        self.assertIsNone(boxes)
        self.assertTrue(engine.np.array_equal(ink, engine.outlined_letters(frame)))
        self.assertTrue(ink[22, 120])

    def test_outlined_word_gap_needs_visual_and_ocr_agreement(self):
        mask = engine.np.zeros((50, 200), "uint8")
        mask[10:40, 50:86] = mask[10:40, 106:150] = 255
        scores = engine.np.array([.999])
        for alternate, expected in [("go home", "go home"), ("go here", "gohome")]:
            with patch.object(engine, "read_strip", side_effect=[
                ("gohome", scores), (alternate, scores)
            ]):
                result = engine.read_outlined_english(None, mask, mask, [(50, 10, 100, 30)])
                self.assertEqual(result[0], expected)
        mask[10:40, 86:106] = 255
        with patch.object(engine, "read_strip", return_value=("together", scores)) as read:
            engine.read_outlined_english(None, mask, mask, [(50, 10, 100, 30)])
            read.assert_called_once()

    def test_outlined_standalone_i_needs_corroboration(self):
        mask = engine.np.zeros((50, 200), "uint8")
        for alt, score, expected in [
            ("(I agree.)", 90, "(I agree.)"),
            ("(I agree.)", 60, "(l agree.)"),
            ("(I disagree.)", 96, "(l agree.)"),
        ]:
            with patch.object(engine, "tesseract_read", return_value=(alt, score)):
                self.assertEqual(engine.check_ambiguous_i(
                    None, mask, "(l agree.)", 98, mask
                ), (expected, 98))

    def test_english_edge_noise_preserves_real_digits(self):
        frame = engine.np.zeros((60, 200), "uint8")
        mask = frame.copy()
        with patch.object(engine, "english_model", return_value=object()), \
             patch.object(engine, "read_english_lines", return_value=("1", 88)):
            mask[:, 50:150] = 255
            self.assertEqual(engine.recognize(None, frame, mask, "eng"), ("", 0))
            mask.fill(0)
            mask[10:50, 97:103] = 255
            self.assertEqual(engine.recognize(None, frame, mask, "eng"), ("1", 88))

    def test_english_dropout_keeps_original_end_until_confirmed(self):
        mask = engine.np.zeros((30, 160), "uint8")
        mask[5:25, 12:80:3] = 255
        reading = ("Room 4", "Room 4", 99)
        blank = ("", "", 0)

        def after_gap():
            group = studio.CaptionGroup(None, bridge_dropout=True)
            group.observe(0, 250, reading, mask)
            self.assertIsNone(group.observe(250, 500, blank, None))
            self.assertEqual(group.cue["end"], 250)
            return studio.CaptionGroup(group.checkpoint(), bridge_dropout=True)

        group = after_gap()
        self.assertIsNone(group.observe(500, 750, reading, mask))
        self.assertEqual((group.cue["start"], group.cue["end"]), (0, 750))
        for value, ink in [(blank, None), (("Room 5", "Room 5", 99), mask),
                           (reading, engine.np.fliplr(mask))]:
            closed = after_gap().observe(500, 750, value, ink)
            self.assertEqual(closed["end"], 250)
        group = studio.CaptionGroup(None)
        group.observe(0, 250, reading, mask)
        self.assertEqual(group.observe(250, 500, blank, None)["end"], 250)

    def test_weak_first_frame_requires_stable_central_letters(self):
        mask = engine.np.zeros((50, 360), "uint8")
        for x in range(125, 236, 10):
            mask[10:35, x:x+3] = 255
        noisy = mask.copy()
        noisy[:, :105] = 255
        weak = "Grblxxg frrnrnst"
        clear = "Some much clearer text."

        def begin(first=weak, score=55):
            g = studio.CaptionGroup(None, english=True)
            g.observe(0, 250, (first, first, score), noisy)
            return studio.CaptionGroup(g.checkpoint(), english=True)

        g = begin()
        self.assertIsNone(g.observe(250, 500, (clear, clear, 99), mask))
        self.assertEqual((g.cue["start"], g.cue["text"]), (0, clear))
        self.assertTrue(engine.np.array_equal(g.mask, mask))
        for group, after in [(begin(score=96), mask), (begin(weak + " 2"), mask),
                             (begin(), engine.np.roll(mask, 5, axis=1)), (begin(), None)]:
            self.assertIsNotNone(group.observe(250, 500, (clear, clear, 99), after))

    def test_local_english_context_and_contiguous_duplicates(self):
        def row(i, text, **kw):
            return dict(id=i, text=text, original=text, start=i*1000, end=i*1000+1000,
                        score=97, reviewed=0, draft=None, proposal=None) | kw

        rows = [row(0, "GPUs can run neural networks."),
                row(1, "An Al assistant."), row(2, "An AI assistant.", score=99),
                row(3, "An AI assistant."), row(4, "An AI assistant.", start=4100),
                row(5, "Ask Al about generative Al."), row(6, "A better Al Pacino role."),
                row(7, "My friend Al's laptop."), row(8, "Al models", reviewed=1),
                row(9, "Al models", draft="AI models", proposal=9),
                row(10, "Al models", original=""), row(11, "An Al?", start=60000, end=61000)]
        updates, removed = cleanup.english_fixes(rows)
        self.assertEqual(removed, [2, 3])
        self.assertEqual(updates, {1: ("An AI assistant.", 4000, 99),
                                   5: ("Ask Al about generative AI.", 6000, 97)})
        self.assertEqual(cleanup.english_fixes([row(0, "Al models cars.")]), ({}, []))

    def test_highlight_stays_in_caption(self):
        if engine.english_model() is None:
            self.skipTest("English line model is unavailable")
        font = ImageFont.truetype(
            str(Path(os.environ["WINDIR"]) / "Fonts" / "arialbd.ttf"), 32
        )
        words = ["Save", "the", "last", "word"]
        for active in range(len(words)):
            image = Image.new("RGB", (450, 100), "#cf9183")
            draw = ImageDraw.Draw(image)
            draw.rounded_rectangle((38, 18, 364, 82), radius=5, fill="#382b28")
            x = 58
            for i, word in enumerate(words):
                draw.text(
                    (x, 31), word, fill="#efb342" if i == active else "white", font=font
                )
                x += font.getlength(word + " ")
            frame = engine.np.asarray(image.convert("L"))
            panel = engine.caption_panel(frame)
            self.assertIsNotNone(panel)
            self.assertEqual(
                engine.read_english_lines(frame, *panel)[0], " ".join(words)
            )

    def test_ocr_bursts_and_protected_readings(self):
        def cue(i, text, **changes):
            return dict(id=i, start=i*125, end=i*125+125, text=text, original=text,
                        score=25, reviewed=0, proposal=None, draft=None) | changes

        fragments = ['hy “M CE A', 'A CE A de', 'CN EEE LL Ne', 'EE. EE. NT',
                     'i ’ -_..', '_ TE', '“ NL\nA -']
        rows = [cue(i, text) for i, text in enumerate(fragments)]
        self.assertEqual(cleanup.ocr_noise_ids(rows), list(range(len(rows))))
        # Interleaved real words, counts and non-Latin scripts survive even
        # if every sample in the surrounding burst has a poor score.
        for text in ["Go!", "No.", "I", "OK", "I'm", "Run!", "Get up", "12", "£5",
                     "…", "好", "沒事。", "一……二……三……", "ဟုတ်ကဲ့"]:
            self.assertEqual(cleanup.ocr_noise_ids(rows + [cue(7, text)]), list(range(7)), text)
        for changes in [dict(reviewed=1), dict(proposal=8, draft="Look"),
                        dict(original="edited"), dict(score=80), dict(end=1250)]:
            self.assertNotIn(7, cleanup.ocr_noise_ids(rows + [cue(7, "_ TE", **changes)]))
        self.assertEqual(cleanup.ocr_noise_ids([cue(i, "CNN") for i in range(5)]), [])
        self.assertEqual(cleanup.ocr_noise_ids([cue(i*10, s) for i, s in enumerate(
            ["EE. EE. NT", "“ NL", "CN —"])]), [])

    def test_final_ocr_cleanup_export_and_undo(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(studio, "DATA", Path(tmp)):
            studio.initialize()
            http = studio.app.test_client()
            headers = {"Host": "127.0.0.1", "X-Frameletter": "1"}
            url = "/api/jobs/sample"
            def lines():
                return http.get(url+"/cues?withUndo=1", headers=headers).json
            def edit(**body):
                return http.post(url+"/edit", headers=headers, json=body).status_code
            with studio.db() as c:
                c.execute("""INSERT INTO jobs(id,state,duration,pos,name,width,height)
                             VALUES('sample','paused',1250,1000,'sample.mp4',640,180)""")
                for i, text in enumerate(["Before", "Keep", "hy “M CE A", "A CE A de",
                                          "CN EEE LL Ne", "EE. EE. NT", "_ TE", "After"]):
                    studio.insert_cue(c, "sample", dict(start=i*125, end=i*125+125,
                                      text=text, original=text, score=20))
                j = studio.job(c, "sample")
            self.assertIsNone(lines()["undo"])
            self.assertEqual(edit(id=2, delete=True), 200)
            manual = lines()["undo"]
            studio.cancel.clear()
            with patch.object(engine, "frames", side_effect=lambda *args: (f for f in ())):
                # Resume with an empty tail. Noise was checkpointed earlier.
                studio.run(j, "")
            result = lines()
            self.assertEqual(result["undo"], manual)
            self.assertEqual([r["text"] for r in result["rows"]], ["Before", "After"])
            self.assertEqual(edit(undo=manual["id"]), 200)
            self.assertEqual(lines()["undo"], {"id":"cleanup", "amount":5})
            for fmt in ("srt", "txt"):
                data = http.get(url+"/export/"+fmt, headers=headers).data.decode()
                self.assertNotIn("CN EEE", data)
                self.assertIn("After", data)
            studio.initialize()
            self.assertEqual(edit(undo="cleanup"), 200)
            self.assertEqual(edit(undo="cleanup"), 400)
            self.assertEqual(len(lines()["rows"]), 8)
            self.assertEqual(lines()["rows"][4]["text"], "CN EEE LL Ne")
            self.assertIsNone(lines()["undo"])

    def test_burmese_reader_selection_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(studio, "DATA", Path(tmp)):
            studio.initialize()
            http = studio.app.test_client()
            headers = {"Host":"127.0.0.1", "X-Frameletter":"1"}
            page = http.get("/", headers=headers).get_data(as_text=True)
            self.assertIn('data-burmese="Kraken"', page)
            self.assertIn('value="burvision"', page)
            ident = studio.import_video(make_clip(Path(tmp), "eng", ["Test"], [1]))
            url = f"/api/jobs/{ident}/start"
            cfg = dict(region=[0,.65,1,.34], lang="mya", budget=10)
            with patch.object(studio.threading, "Thread"), patch.object(studio, "current", None):
                bad = dict(cfg, lang="eng", mode="burvision")
                self.assertEqual(http.post(url, headers=headers, json=bad).status_code, 400)
                for mode, rerun, expected in [("local", False, "Kraken"),
                                              ("burvision", True, "BurVision-Lite"),
                                              ("tesseract", True, "Tesseract"),
                                              ("local", False, "Tesseract")]:
                    data = dict(cfg, mode=mode, rerun=rerun)
                    response = http.post(url, headers=headers, json=data)
                    self.assertEqual(response.status_code, 200, response.json)
                    j = response.json["job"]
                    self.assertEqual((j["mode"], j["local_reader"]), ("local", expected))
                    url = f"/api/jobs/{j['id']}/start"
                    studio.current = None
                    studio.initialize()

    def test_english_v4_selection_and_separate_rerun(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(studio, "DATA", Path(tmp)):
            studio.initialize()
            http = studio.app.test_client()
            headers = {"Host":"127.0.0.1", "X-Frameletter":"1"}
            ident = studio.import_video(make_clip(Path(tmp), "eng", ["Test"], [1]))
            url = f"/api/jobs/{ident}/start"
            cfg = dict(region=[0,.65,1,.34], lang="eng", mode="english_v4", budget=10)
            self.assertEqual(http.post(url, headers=headers, json=dict(cfg,lang="chi_sim")).status_code,400)
            with patch.object(engine, "installed_english_model", return_value=None):
                self.assertEqual(http.post(url, headers=headers, json=cfg).status_code,400)
                self.assertNotIn("english_v4",studio.available_profiles())
            with patch.object(studio.threading, "Thread"), patch.object(studio, "current", None):
                for rerun,mode,expected in [(False,"english_v4","PP-OCRv4 English"),
                                            (False,"local","PP-OCRv4 English"),(True,"local","PP-OCRv6 Small")]:
                    response = http.post(url,headers=headers,json=dict(cfg,mode=mode,rerun=rerun))
                    self.assertEqual(response.status_code,200,response.json)
                    result=response.json["job"]
                    self.assertEqual((result["mode"],result["local_reader"]),("local",expected))
                    self.assertEqual(result["id"]!=ident,rerun)
                    studio.current=None
                    studio.initialize()
            with studio.db() as c:
                self.assertEqual(studio.job(c,ident)["model"],engine.ENGLISH_V4)

    def test_stop_before_credits(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(studio, "DATA", Path(tmp)):
            studio.initialize()
            path = make_clip(Path(tmp), "eng", ["First line", "Last line", "Credits"], [11, 2, 2])
            http = studio.app.test_client()
            headers = {"Host":"127.0.0.1","X-Frameletter":"1"}
            ident = studio.import_video(path)
            url = f"/api/jobs/{ident}"
            cfg = dict(lang="eng", region=[0,.65,1,.34], mode="local", budget=10)
            def start(**extra):
                return http.post(url+"/start",headers=headers,json={**cfg,**extra})
            for bad in [True,0,-1,15001,4.5,"12000"]:
                self.assertEqual(start(ocr_end=bad).status_code,400)
            with patch.object(studio.threading,"Thread"), patch.object(studio,"current",None):
                result = start(ocr_end=12675).json["job"]
                self.assertEqual((result["duration"],result["ocr_end"]),(15000,12675))
                studio.current=None
                studio.initialize()
                self.assertEqual(start(ocr_end=None).json["job"]["ocr_end"],12675)
            with studio.db() as c:
                j = studio.job(c,ident)
            studio.run(j,"")
            with studio.db() as c:
                done=studio.job(c,ident)
                self.assertEqual((done["state"],done["pos"],done["duration"]),("complete",12675,15000))
            cues=http.get(url+"/cues",headers=headers).json
            self.assertEqual([r["text"] for r in cues],["First line","Last line"])
            self.assertEqual(cues[-1]["end"],12675)
            srt=http.get(url+"/export/srt",headers=headers).get_data(as_text=True)
            self.assertIn("00:00:12,675",srt)
            self.assertNotIn("Credits",srt)
            self.assertEqual(studio.saved_runs(studio.inspect_video(path))[0]["ocr_end"],12675)
            with patch.object(studio.threading,"Thread"), patch.object(studio,"current",None):
                fresh=start(rerun=True,ocr_end=None).json["job"]
                self.assertIsNone(fresh["ocr_end"])
                self.assertNotEqual(ident,fresh["id"])
            with studio.db() as c:
                self.assertEqual(studio.job(c,ident)["ocr_end"],12675)

    def test_selected_range_resume_and_export(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(studio,"DATA",Path(tmp)):
            studio.initialize()
            path=make_clip(Path(tmp),"eng",["Intro","First line","Last line","Credits"],[1,10,4,2])
            ident=studio.import_video(path)
            http=studio.app.test_client()
            headers={"Host":"127.0.0.1","X-Frameletter":"1"}
            url=f"/api/jobs/{ident}"
            def start(**extra):
                cfg=dict(lang="eng",region=[0,.65,1,.34],mode="local",budget=10)
                return http.post(url+"/start",headers=headers,json={**cfg,**extra})
            for bad in [True,-1,17000,17001,3.5,"1200"]:
                self.assertEqual(start(ocr_start=bad).status_code,400)
            for stop in [1200,1375]:
                self.assertEqual(start(ocr_start=1375,ocr_end=stop).status_code,400)

            def launch(**kwargs):
                with patch.object(studio.threading,"Thread"), patch.object(studio,"current",None):
                    result=start(**kwargs)
                    self.assertEqual(result.status_code,200,result.json)
                    return result.json["job"]
            first=launch(ocr_start=1375,ocr_end=14675)
            self.assertEqual((first["ocr_start"],first["pos"],first["duration"]),(1375,1375,17000))
            with studio.db() as c:
                j=studio.job(c,ident)
            chunks=pipeline.local_chunks
            def interrupt(*args):
                for offset,frames in chunks(*args):
                    if offset>1375:
                        studio.cancel.set()
                    yield offset,frames
            with patch.object(pipeline,"local_chunks",interrupt):
                studio.run(j,"")
            with studio.db() as c:
                paused=studio.job(c,ident)
                self.assertEqual((paused["state"],paused["pos"]),("paused",13375))
            resumed=launch(ocr_start=0,ocr_end=None)
            self.assertEqual((resumed["ocr_start"],resumed["pos"],resumed["ocr_end"]),(1375,13375,14675))
            with studio.db() as c:
                j=studio.job(c,ident)
            studio.run(j,"")
            cues=http.get(url+"/cues",headers=headers).json
            self.assertEqual([r["text"] for r in cues],["First line","Last line"])
            self.assertEqual((cues[0]["start"],cues[-1]["end"]),(1375,14675))
            srt=http.get(url+"/export/srt",headers=headers).get_data(as_text=True)
            self.assertIn("00:00:01,375 -->",srt)
            self.assertIn("--> 00:00:14,675",srt)
            match=studio.saved_runs(studio.inspect_video(path))[0]
            self.assertEqual((match["ocr_start"],match["ocr_end"]),(1375,14675))
            fresh=launch(rerun=True,ocr_start=4000,ocr_end=None)
            self.assertEqual((fresh["ocr_start"],fresh["pos"],fresh["ocr_end"]),(4000,4000,None))
            self.assertNotEqual(ident,fresh["id"])

    def test_cloud_stop_before_credits(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(studio,"DATA",Path(tmp)):
            studio.initialize()
            path=make_clip(Path(tmp),"eng",["Intro","Hello there","Credits"],[1,1,1])
            ident=studio.import_video(path)
            with studio.db() as c:
                j=studio.job(c,ident)
            j.update(region="[0,0.65,1,0.34]",mode="gemini",budget=10,ocr_start=1000,pos=1000,ocr_end=2000)
            studio.cancel.clear()
            with patch.object(engine,"gemini",return_value="Hello there") as remote, \
                 patch.object(engine,"frames",wraps=engine.frames) as scan:
                studio.run(j,"dummy")
                self.assertEqual(scan.call_args.args[1:],(1000,2000))
                remote.assert_called_once()
            with studio.db() as c:
                self.assertEqual(studio.job(c,ident)["pos"],2000)
                self.assertEqual([tuple(r) for r in c.execute("SELECT text,start,end FROM cues")],[("Hello there",1000,2000)])

    def test_sampling_settings_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(studio, "DATA", Path(tmp)):
            studio.initialize()
            http = studio.app.test_client()
            headers = {"Host":"127.0.0.1", "X-Frameletter":"1"}
            def save(fps):
                return http.post("/api/settings", headers=headers, json={"fps":fps})
            self.assertEqual(http.get("/api/settings", headers=headers).json["fps"], 4)
            for bad in (0, 1, 5, 16, True, "4", 4.0, None):
                self.assertEqual(save(bad).status_code, 400)
            ident = studio.import_video(make_clip(Path(tmp), "eng", ["Test"], [1]))
            url = f"/api/jobs/{ident}/start"
            cfg = dict(region=[0,.65,1,.34], lang="eng", mode="local", budget=10)
            def start(rerun=False):
                with patch.object(studio.threading, "Thread") as worker:
                    response = http.post(url, headers=headers, json=dict(cfg,rerun=rerun))
                    self.assertEqual(response.status_code, 200, response.json)
                    j = worker.call_args.kwargs["args"][0]
                    studio.current = None
                self.assertEqual(response.json["job"]["fps"], j["fps"])
                return j
            first = start()
            self.assertEqual(first["fps"], 4)
            self.assertEqual([t for t,_ in engine.frames(first,0,1000)], list(range(0,1000,250)))
            self.assertEqual(save(8).json["fps"], 8)
            studio.initialize()  # Interrupted run becomes paused on restart.
            self.assertEqual(http.get("/api/settings", headers=headers).json["fps"], 8)
            self.assertEqual(start()["fps"], 4)
            studio.initialize()
            fresh = start(rerun=True)
            self.assertNotEqual(fresh["id"], ident)
            self.assertEqual(fresh["fps"], 8)
            self.assertEqual([t for t,_ in engine.frames(fresh,0,1000)], list(range(0,1000,125)))
            self.assertEqual(save(4).json["fps"], 4)

    def test_legacy_sampling_rate(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(studio, "DATA", Path(tmp)):
            studio.initialize()
            with studio.db() as c:
                c.execute("ALTER TABLE jobs DROP COLUMN fps")
                c.execute("ALTER TABLE settings DROP COLUMN fps")
                c.execute("INSERT INTO settings(id,model) VALUES(1,'gemini-test')")
                c.execute("INSERT INTO jobs(id,state) VALUES('old','paused'),('saved','complete')")
            studio.initialize()
            with studio.db() as c:
                self.assertEqual(studio.job(c,"old")["fps"], 8)
                self.assertEqual(studio.job(c,"saved")["fps"], 8)
                self.assertEqual(tuple(c.execute("SELECT fps,model FROM settings").fetchone()),(4,"gemini-test"))

    def test_single_sample_number_change(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            studio, "DATA", Path(tmp)
        ):
            studio.initialize()
            lines = ["The war at No. 5", "The war at No. 4", "The war at No. 5"]
            path = make_clip(Path(tmp), "eng", lines, [1, 0.125, 1])
            ident = studio.import_video(path)
            with studio.db() as c:
                job = studio.job(c, ident)
            job["fps"] = 8
            job["region"] = "[0,0.65,1,0.34]"
            studio.cancel.clear()
            studio.run(job, "")
            with studio.db() as c:
                result = [
                    tuple(r)
                    for r in c.execute(
                        "SELECT start,end,text FROM cues WHERE job=? ORDER BY start",
                        (ident,),
                    )
                ]
            self.assertEqual(
                result,
                [(0, 1000, lines[0]), (1000, 1125, lines[1]), (1125, 2125, lines[2])],
            )

    def test_extraction_suggestions_and_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(studio, "DATA", Path(tmp)):
            studio.initialize()
            http = studio.app.test_client()
            headers = {"Host": "127.0.0.1", "X-Frameletter": "1"}
            with studio.db() as c:
                c.execute("INSERT INTO jobs(id,state,mode,name) VALUES('job','complete','gemini','clip.mp4')")
                for i, (original, draft) in enumerate([("Keep this", ""), ("", "New line"), ("Typo", "Fixed")]):
                    group = studio.CaptionGroup(None)
                    group.observe(i*1000, i*1000+500, (original or draft, original, 65), None, draft)
                    group = studio.CaptionGroup(json.loads(json.dumps(group.checkpoint())))
                    group.observe(i*1000+500, i*1000+1000, (original or draft, original, 65), None, draft)
                    studio.insert_cue(c, "job", group.cue)
            url = "/api/jobs/job"
            def exported():
                return http.get(url+"/export/txt", headers=headers).data.decode().splitlines()
            self.assertEqual(exported(), ["Keep this", "Typo"])
            rows = http.get(url+"/cues", headers=headers).json
            self.assertEqual(http.post(url+"/edit", headers=headers, json=dict(
                id=rows[0]["id"], delete=True)).status_code, 400)
            for row, choice in zip(rows, ("keep","approve","keep")):
                self.assertEqual(http.post(url+"/suggestions", headers=headers, json=dict(
                    proposal=row["proposal"], choice=choice)).status_code, 200)
            self.assertEqual(exported(), ["Keep this", "New line", "Typo"])
            self.assertEqual(http.get("/api/jobs", headers=headers).json[0]["suggestions"], 0)

    def test_gemini_budget_and_recovery(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            studio, "DATA", Path(tmp)
        ):
            studio.initialize()
            path = make_clip(Path(tmp), "eng", ["First line", "Last line"], [1, 1])
            for fail in (False, True):
                ident = studio.import_video(path)
                with studio.db() as c:
                    job = studio.job(c, ident)
                job.update(region="[0,0.65,1,0.34]", mode="gemini", budget=1)
                studio.cancel.clear()
                with patch.object(
                    engine,
                    "gemini",
                    return_value="Verified line",
                    side_effect=TimeoutError() if fail else None,
                ) as remote:
                    studio.run(job, "test-only")
                    remote.assert_called_once()
                with studio.db() as c:
                    done = studio.job(c, ident)
                    self.assertEqual((done["state"], done["calls"]), ("complete", 1))
                    rows = c.execute(
                        "SELECT text,original FROM cues WHERE job=? ORDER BY start",
                        (ident,),
                    ).fetchall()
                    self.assertEqual(
                        tuple(rows[0]),
                        ("First line", "First line"),
                    )
                    draft = c.execute("SELECT draft FROM cues WHERE job=? ORDER BY start", (ident,)).fetchone()[0]
                    self.assertEqual(draft, None if fail else "Verified line")
                    self.assertEqual(rows[-1]["text"], "Last line")

    @unittest.skipUnless(
        os.getenv("FRAMELETTER_LONG_TEST") == "1", "optional four-hour scan"
    )
    def test_four_hours(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            studio, "DATA", Path(tmp)
        ):
            studio.initialize()
            path = Path(tmp) / "four-hours.mp4"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=black:s=320x96:r=1",
                    "-vf",
                    "drawtext=fontfile='C\\:/Windows/Fonts/arial.ttf':text='Final scene':fontsize=25:fontcolor=white:x=80:y=68:enable='gte(t,14396)'",
                    "-t",
                    "14400",
                    "-c:v",
                    "libx264",
                    "-threads",
                    "1",
                    "-g",
                    "12",
                    str(path),
                ],
                check=True,
            )
            ident = studio.import_video(path)
            with studio.db() as c:
                j = studio.job(c, ident)
            j["region"] = "[0,0.5,1,0.5]"
            studio.run(j, "")
            with studio.db() as c:
                done = studio.job(c, ident)
                self.assertEqual((done["state"], done["pos"]), ("complete", 14400000))
                cue = c.execute(
                    "SELECT start,end,text FROM cues WHERE job=?", (ident,)
                ).fetchone()
                self.assertEqual(tuple(cue), (14396000, 14400000, "Final scene"))

    def exercise(self, folder, lang, test_lines, mode="local"):
        path = make_clip(folder, lang, ["", *test_lines, ""], [10, 4, 2, 1])
        ident = studio.import_video(path)
        url = f"/api/jobs/{ident}"
        http = studio.app.test_client()

        def post(route, data):
            res = http.post(
                url + route,
                json=data,
                headers={"X-Frameletter": "1", "Host": "127.0.0.1"},
            )
            self.assertEqual(res.status_code, 200, res.json)

        def get(route):
            return http.get(url + route, headers={"Host": "127.0.0.1"})

        def wait():
            for _ in range(1200):
                if studio.current is None:
                    return
                time.sleep(0.05)
            self.fail("Timed out")

        original = studio.pipeline.local_chunks

        def interrupted(*args):
            for start, samples in original(*args):
                if start >= 12000:
                    studio.cancel.set()
                yield start, samples

        cfg = dict(region=[0, 0.65, 1, 0.34], lang=lang, mode=mode, budget=10)
        with patch.object(studio.pipeline, "local_chunks", interrupted):
            post("/start", cfg)
            wait()
        with studio.db() as c:
            saved = studio.job(c, ident)
            self.assertEqual((saved["state"], saved["pos"]), ("paused", 12000))
            if lang in ("chi_sim", "chi_tra") and chinese.model() is not None:
                self.assertEqual(studio.public(saved)["local_reader"], "PP-OCRv6 Medium")
            if lang == "eng" and engine.english_model() is not None:
                self.assertEqual(studio.public(saved)["local_reader"],
                                 "PP-OCRv4 English" if mode=="english_v4" else "PP-OCRv6 Small")
        post("/start", cfg)
        wait()
        rows = get("/cues").json
        self.assertEqual(
            [r["text"].replace(" ", "") for r in rows],
            [s.replace(" ", "") for s in test_lines],
        )
        self.assertEqual(
            [(r["start"], r["end"]) for r in rows], [(10000, 14000), (14000, 16000)]
        )
        self.assertTrue(get("/frame?ms=10000").data.startswith(b"\xff\xd8"))
        for fmt in ("srt", "txt"):
            self.assertIn(
                rows[-1]["text"], get("/export/" + fmt).get_data(as_text=True)
            )
        post("/edit", dict(id=rows[0]["id"], text="Corrected", start=10125, end=14000))
        self.assertIn(
            "00:00:10,125 --> 00:00:14,000", get("/export/srt").get_data(as_text=True)
        )
        self.assertTrue(
            get("/export/txt").get_data(as_text=True).startswith("Corrected")
        )
        print(
            f"{lang}: verified OCR, timing, checkpoint resume, preview, edit and both exports"
        )

    def test_english_v4_extraction(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(studio, "DATA", Path(tmp)):
            studio.initialize()
            self.exercise(Path(tmp), "eng", ["Open the door.", "See you tomorrow."], "english_v4")

    def test_scripts(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            studio, "DATA", Path(tmp)
        ):
            studio.initialize()
            for lang, lines in [
                ("eng", ["Open the door.", "See you tomorrow."]),
                ("chi_sim", ["我们学习中文", "请打开这扇门"]),
                ("chi_tra", ["我們學習中文", "請打開這扇門"]),
                ("mya", ["မင်္ဂလာပါ", "ကျေးဇူးတင်ပါတယ်"]),
            ]:
                with self.subTest(lang=lang):
                    self.exercise(Path(tmp), lang, lines)


if __name__ == "__main__":
    unittest.main()
