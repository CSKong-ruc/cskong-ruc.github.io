"""Parse an offline example or fetch a single authorized People's Daily edition."""
import argparse
from datetime import date
from pathlib import Path
import re
from urllib.parse import urljoin

import scrapy
from scrapy.crawler import CrawlerProcess
from scrapy.exceptions import DropItem
from scrapy.http import HtmlResponse

BASE = "https://paper.people.com.cn/rmrb/pc/"
FIXTURE = Path(__file__).with_name("fixture.html")


class CleanArticles:
    def __init__(self):
        self.seen = set()

    def process_item(self, item, spider=None):
        for field in ("title", "text"):
            item[field] = " ".join(item[field].split())
            if not item[field]:
                raise DropItem(f"缺少 {field}")
        if item["text"] in self.seen:
            raise DropItem("重复报道")
        self.seen.add(item["text"])
        return item


class Daily(scrapy.Spider):
    name = "daily"
    allowed_domains = ["paper.people.com.cn"]
    custom_settings = {
        "ROBOTSTXT_OBEY": True,
        "REDIRECT_ENABLED": False,
        "METAREFRESH_ENABLED": False,
        "COOKIES_ENABLED": False,
        "DOWNLOAD_DELAY": 2,
        "DOWNLOAD_DELAY_JITTER": 0,
        "CONCURRENT_REQUESTS_PER_DOMAIN": 1,
        "DOWNLOAD_TIMEOUT": 15,
        "DOWNLOAD_MAXSIZE": 2_000_000,
        "RETRY_ENABLED": False,
        "USER_AGENT": "NewsQAResearch/1.0",
        "ITEM_PIPELINES": {CleanArticles: 100},
        "LOG_LEVEL": "WARNING",
    }

    def __init__(self, day, page=1, limit=10, fixture=False, **kwargs):
        super().__init__(**kwargs)
        self.day, self.limit, self.fixture = day, limit, fixture
        self.layout = f"{BASE}layout/{day:%Y%m/%d}/node_{page:02d}.html"
        self.prefix = f"{BASE}content/{day:%Y%m/%d}/"

    async def start(self):
        if self.fixture:
            response = HtmlResponse(url=FIXTURE.as_uri(), body=FIXTURE.read_bytes(), encoding="utf-8")
            yield self.article(response)
        else:
            yield scrapy.Request(self.layout)

    def parse(self, response):
        seen = set()
        for href in response.css("a::attr(href), area::attr(href)").getall():
            url = urljoin(response.url, href).split("#", 1)[0]
            if not re.fullmatch(re.escape(self.prefix) + r"content_\d+\.html", url):
                continue
            if url not in seen:
                seen.add(url)
                yield scrapy.Request(url, callback=self.article)
                if len(seen) >= self.limit:
                    break

    def article(self, response):
        title = response.xpath("normalize-space(string((//h1)[1]))").get()
        if not title:
            title = response.css('meta[name="ArticleTitle"]::attr(content)').get("")
        if not title.strip():
            title = response.css("title::text").get("")
        for selector in ("#ozoom p", "#articleContent p", ".article_con p", "article p"):
            paragraphs = response.css(selector).xpath("string(.)").getall()
            if paragraphs:
                break
        return {"url": "sample:01" if self.fixture else response.url,
                "title": title, "date": self.day.isoformat(), "text": " ".join(paragraphs)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--fixture", action="store_true", help="仅读取本地模拟 HTML")
    source.add_argument("--date", type=date.fromisoformat, help="单日版面 YYYY-MM-DD")
    p.add_argument("--page", type=int, default=1, choices=range(1, 100), metavar="1-99")
    p.add_argument("--limit", type=int, default=10, choices=range(1, 31), metavar="1-30")
    p.add_argument("--out", type=Path, required=True, help="新建本地 JSONL，已有文件不会覆盖")
    args = p.parse_args()
    if args.out.exists() or args.out.suffix.lower() != ".jsonl":
        p.error("请使用尚不存在的 .jsonl 输出文件名")
    process = CrawlerProcess({
        "FEED_MODE": "create",
        "MEMUSAGE_ENABLED": False,
        "TELNETCONSOLE_ENABLED": False,
        "LOG_LEVEL": "WARNING",
        "FEEDS": {args.out.resolve().as_uri(): {
            "format": "jsonlines", "encoding": "utf-8", "store_empty": False,
        }},
    })
    process.crawl(Daily, day=args.date or date(2024, 6, 1), page=args.page,
                  limit=args.limit, fixture=args.fixture)
    process.start()
    if not args.out.is_file() or not args.out.stat().st_size:
        raise SystemExit("没有写入文章。请检查访问权限、版面、网页结构及日志。")
    print(f"已保存 {args.out.name}")


if __name__ == "__main__":
    main()
