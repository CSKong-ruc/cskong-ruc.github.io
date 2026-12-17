import io
import json
import unittest
from datetime import date
from unittest.mock import patch

from scrapy.exceptions import DropItem
from scrapy.http import HtmlResponse

import newsqa as qa
from crawl import CleanArticles, Daily, FIXTURE


class Tests(unittest.TestCase):
    question = "松湾图书馆夜读开放到几点？"

    def setUp(self):
        self.index = qa.Index(qa.load(qa.SAMPLE))

    def test_retrieval(self):
        count, hits = self.index.search(self.question)
        self.assertEqual(count, 5)
        self.assertEqual(hits[0].article["url"], "sample:01")
        self.assertIn("晚上九点", qa.excerpt(hits[0].article["text"], self.question, 180))
        self.assertEqual(qa.respond(self.question, hits)[1], [1])
        self.assertEqual(qa.respond(self.question, hits, "open")[1], [1, 2, 3])

    def test_rerank_and_limits(self):
        _, sample = self.index.search("松湾图书馆夜读有哪些配套服务？")
        self.assertTrue(any(a.bm25 < b.bm25 for a, b in zip(sample, sample[1:])))
        corpus = [dict(title="音乐会", text=f"音乐会将在剧场举行，第{i}场。", date="2024-06-01")
                  for i in range(120)]
        n, hits = qa.Index(corpus).search("音乐会剧场")
        self.assertEqual((n, len(hits)), (100, 10))
        self.assertTrue(all(a.cosine >= b.cosine for a, b in zip(hits, hits[1:])))
        self.assertEqual(len(json.loads(qa.messages("音乐会剧场", hits, "fact")[1]["content"])["articles"]), 10)

    @patch("newsqa.build_opener")
    def test_no_evidence(self, opener):
        for q in ("？", "火星探测器何时抵达？", "火星科考基地移民图书馆演讲？"):
            _, hits = self.index.search(q)
            self.assertEqual(qa.respond(q, hits, api={"model": "mock"}), (qa.ABSTAIN, []))
        opener.assert_not_called()

    @patch("newsqa.build_opener")
    def test_api_and_citations(self, opener):
        _, hits = self.index.search(self.question)
        api = {"endpoint": "http://127.0.0.1:8080/v1/chat/completions", "model": "mock", "key": ""}
        for ids, expected in [([1], [1]), ([99], []), ([True], []), ([], [])]:
            content = json.dumps({"answer": "晚上九点。", "sources": ids})
            reply = {"choices": [{"message": {"content": content}}]}
            opener.return_value.open.return_value = io.BytesIO(json.dumps(reply).encode())
            answer, sources = qa.respond(self.question, hits, api=api)
            self.assertEqual(sources, expected)
            self.assertEqual(answer, "晚上九点。" if expected else qa.ABSTAIN)
            request = opener.return_value.open.call_args.args[0]
            body = json.loads(request.data)
            payload = json.loads(body["messages"][1]["content"])
            self.assertEqual(payload["question"], self.question)
            self.assertEqual(payload["articles"][0]["title"], hits[0].article["title"])

    def test_scope(self):
        spider = Daily(date(2024, 6, 1), limit=1)
        links = ["https://example.org/out", "../../../../../another-day", spider.prefix + "content_42.html#A",
                 spider.prefix + "content_43.html"]
        html = "".join(f'<a href="{link}"></a>' for link in links)
        resp = HtmlResponse(url=spider.layout, body=html.encode(), encoding="utf-8")
        self.assertEqual([r.url for r in spider.parse(resp)], [spider.prefix + "content_42.html"])

    def test_fixture(self):
        spider = Daily(date(2024, 6, 1), fixture=True)
        response = HtmlResponse(url=FIXTURE.as_uri(), body=FIXTURE.read_bytes(), encoding="utf-8")
        pipeline = CleanArticles()
        item = pipeline.process_item(spider.article(response))
        self.assertEqual(item["title"], "松湾图书馆延长夜读时间")
        self.assertIn("晚上九点", item["text"])
        self.assertNotIn("此行", item["text"])
        with self.assertRaises(DropItem):
            pipeline.process_item(dict(item))
        with self.assertRaises(DropItem):
            pipeline.process_item(dict(item, title=" "))

    def test_blank_headline_falls_back_to_page_title(self):
        spider = Daily(date(2024, 6, 1))
        html = "<title>夜读开放</title><h1> </h1><div id='ozoom'><p>模拟报道。</p></div>"
        response = HtmlResponse(url=spider.prefix + "content_12.html",
                                body=html.encode(), encoding="utf-8")
        item = CleanArticles().process_item(spider.article(response))
        self.assertEqual(item["title"], "夜读开放")


if __name__ == "__main__":
    unittest.main()
