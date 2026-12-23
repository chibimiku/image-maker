# 推特（X / Twitter）抓取选项（2026-12 调研）

本机直连 x.com 超时；走本机代理（默认 `http://127.0.0.1:7897`）可访问。下面是当前（2026-12-23）实测/检索到的可用方案。

## 1. X 访客 GraphQL（脚本默认，`--api guest`）

- 需要 HTTP 代理；脚本 `twitter_person.py` 用公开 web bearer + `POST https://api.x.com/1.1/guest/activate.json` 拿 guest token，
  再调 `https://x.com/i/api/graphql/{qid}/UserByScreenName` 与 `.../UserTweets`。
- 当前 query id：UserByScreenName `sLVLhk0bGj3MVFEKTdax1w`，UserTweets `E3opETHurmVJflFsUBVuUQ`（失效时从 x.com 前端 JS 重新提取，用参数覆盖）。
- **限制**：未登录访客只能看到账号置顶 + 最近约 5 条推文，随即 `TimelineTerminateTimeline`；Media/Replies/Search 会跳登录页。
  2026-12 实测 x.com 的 profile 页是服务端渲染 HTML，但仍只给最近几条（与 Scrape.do 的 2026-11 文章一致）。
- 结论：适合快速拿几条最新图，不适合抓 50 张历史作品。

## 2. 登录 Cookie（仍走 GraphQL，无需第三方服务）

- 环境变量 `X_AUTH_TOKEN`、`X_CT0`（或 `--auth-token` / `--ct0`）→ 脚本设置 `auth_token`、`ct0` cookie，可拉完整时间线（含媒体）。
- Cookie 只在内存使用，不落盘不打印。风险：账号可能被风控，需自行承担。

## 3. SocialData API（第三方，推荐给"稳定全量"）

- 官网/文档：https://docs.socialdata.tools/ ，域名 `https://api.socialdata.tools`
- 鉴权：`Authorization: Bearer YOUR_API_KEY`（每月无订阅，按量计费；2026-12 价格约 **$0.0002 / tweet**，$0.0002 / profile）
- 关键端点：
  - 用户：`GET https://api.socialdata.tools/twitter/user/{username}`
  - 用户时间线：`GET https://api.socialdata.tools/twitter/user/{user_id}/tweets?cursor=...`（约 20 条/页，`next_cursor` 翻页）
  - 含回复：`.../tweets-and-replies`；搜索：`/twitter/search?query=from:USERNAME`（支持 X 高级搜索操作符）
- 脚本接入：`python skills/character-photo-ref/scripts/twitter_person.py --api socialdata --screen-name <handle> --slug <slug>`，
  key 放 `SOCIALDATA_API_KEY` 或 `IMAGE_MAKER_SOCIALDATA_API_KEY` 环境变量；无需本机代理。
- 返回的 tweet 对象一般含 `full_text`、`tweet_created_at`、`entities/extended_entities.media`（脚本已兼容两种取值）；402 = 余额不足。
- 该服务提供 MCP server（14 个只读工具）与监控 webhook。

## 4. Apify（第三方，按结果计费，REST API）

- Apify 上多个社区 Actor：如 `kaitoeasyapi/twitter-scraper`（约 $0.10/1K）、`silentflow/x-timeline-scraper`（无需登录，含图片/视频/点赞）、
  `apidojo/tweet-scraper`（约 $0.40/1K）、`scrapesage/twitter-scraper`（基于公开 syndication 数据，免登录）、
  `backchannelx/x-posts-scraper` 等。具体价格/可用性以 Apify Store 页面为准。
- 调用方式：`POST https://api.apify.com/v2/acts/<actor-id>/run-sync-get-dataset-items?token=<APIFY_TOKEN>`（同步拿结果），
  或先 `.../runs?token=` 再轮询 dataset；Actor 的 input schema 各异（常见 `searchQueries`/`sort`/`maxResults` 或 `usernames`）。
- 适合批量/多账号，但要注册并充值；无免费长期额度。

## 5. Scrape.do（网页抓取 API，带代理池）

- `GET https://api.scrape.do/?token=<TOKEN>&url=https%3A%2F%2Fx.com%2F<user>`，按请求计费；
  2026-11 文章实测：登录态外只拿到最新几条推文，Media/Replies/Search 仍跳登录；可直接解析服务端渲染 HTML（无需 JS 渲染）。
- 适合单页/最新帖子的托管代理抓取，不适合全量历史。

## 6. 其他与停服

- **twitterapi.io（Prism Digital）**：官网 2026-12-23 显示「permanently discontinued effective December 19, 2026」，新注册/充值已停，
  不要再接入。
- 官方 X API：v2 需要 OAuth/app 付费档，按 post/user 计费（https://docs.x.com/x-api/getting-started/pricing）。
- 开源 `twscrape` / `twikit` 等：依赖账号登录，需自备账号并处理风控；Nitter 公共实例大多已不可用。
- 本机现有 `.env`/环境变量里没有 APIFY/TWITTERAPI/SOCIALDATA 相关 key，需用户自行注册后设置环境变量。
