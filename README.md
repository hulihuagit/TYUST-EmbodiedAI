# 具身智能研究中心 网站（TYUST-EmbodiedAI）

基于 Jekyll + GitHub Pages 的静态网站，线上地址：

- https://hulihuagit.github.io/TYUST-EmbodiedAI/
- 仓库：`hulihuagit/TYUST-EmbodiedAI`（`main` 分支）
- 相关独立仓库：`hulihuagit/TYUST-AncientArch`（古建方向，同技术栈，独立维护）

> 网站原为「太原科技大学 具身智能实验室」，现已更名为「具身智能研究中心 / Embodied Intelligence Research Center」，是一个综合多家单位研究力量的开放性研究团队。
> 页面上的「太原科技大学」「Taiyuan University of Science and Technology」「具身智能实验室」等文字已全部移除；仓库名、`baseurl`、GitHub URL 以及成员邮箱域名（如 `@tyust.edu.cn`）仍然保留。

---

## 一、当前任务 / 待办

### 1. 「科研成果」页（已完成 2026-12-25）
- 已改为数据驱动：`_data/publications.yml` + `publications.html` 模板渲染，按 **论文 / 专利 / 项目 / 软著** 四大板块罗列（项目已移到专利之后），顶部提供吸顶锚点导航与搜索框。
- 数据来源：胡立华老师主页（https://cs.tyust.edu.cn/info/1114/1867.htm）、余淼老师主页（https://xt.zut.edu.cn/info/1019/2398.htm）、姚晓玲老师简历 PDF、牛雪莹老师简介与论文 PDF、胡建华老师论文与专利清单、4 份 2026 年软件著作权登记证书，以及中心学生 3 篇论文（范成龙、尹荣荣、付明源，PDF 存放于 `assets/papers/`）。
- 当前收录：15 项科研项目（教研项目及「校青年基金」「校博士启动基金」等无具体名称的项目已删除，按起始年份倒序，未注明起止时间的排在末尾且年份留空）、95 篇论文（含牛雪莹老师 2026 年 2 篇、胡建华老师 28 篇；付明源论文按在线发表年归入 2026，卷期标注为 `204 (2027)`）、19 项专利（含胡建华老师 15 件发明专利）、6 项软著（含 2026 年 5 项）；论文条目不显示 CCF/SCI/作者排序等备注，多人成果小标签由 `members` 字段列出全部中心成员。
- 「最新成果推送」改为滑窗式（左右箭头、圆点、触摸滑动），自动收录最新一年（当前 2026）中心教师与同学的论文，共 8 篇；搜索时滑窗自动展开为静态列表。
- 首页「研究方向」为触觉感知、动态视觉、姿态估计、运动规划、三维感知五项；代表项目可配置 `media` 字段（视频或图片），当前已嵌入磁触觉物体识别演示与无人机追踪系统演示两段视频。
- 页面不显示任何统计数字/数量徽章；四个板块各有「收起 / 展开」折叠按钮；顶部搜索框支持多关键词（空格分隔、同时匹配）实时筛选论文、专利、项目、软著与最新成果卡片。
- 「最新成果推送」置于成果页开头，卡片支持：中英文标题、期刊卷期页码、DOI/官方链接、关键词标签、折叠摘要、PDF 下载；全量论文一览为紧凑学术列表，学生与老师条目格式统一（右侧显示归属标签），作者字体统一不加粗。
- 「关于」页末尾（联系方式已删除）在团队成员与学生风采之间加了分割线（`.about-divider`），并保留「学生风采」（喜报式暖红鎏金荣誉墙，3:4 竖版照片完整显示人脸 + 静态星标，无飞屏/循环动画；展示顺序由 `spotlight_students` 决定，照片/年级取自 `members.yml`，论文取自 `papers`、软著取自 `software` 自动匹配，含论文或软著的学生均可展示）和「科研现场」（两段 3 秒静音循环视频，共约 245 KB，配文「事件相机课题组的同学们正在认真投入地采集数据」），均可通过 `_config.yml` 的 `features` 开关隐藏。

### 2. 其他后续
- 成员信息与飞书汇总页保持同步：`_data/members.yml` + `assets/images/members/`（飞书来源：https://miymrl0seaa.feishu.cn/wiki/G46wwBIiCi7sq3kbnUbcCrhDnFj）
- 项目代码目前全部隐藏（只保留介绍页与下载链接）；如要公开，把代码复制回 `projects/.../` 对应目录后提交即可
- 如需重新启用「声望值」模块，数据字段与公式需另行设计（当前已整体移除）

---

## 二、目录结构与关键文件

```
TYUST-EmbodiedAI/
├── _config.yml                     # 站点标题、description、url、baseurl、features 开关
├── _data/
│   ├── research.yml                # 五个研究方向 + 代表项目与展示媒体（首页与 research 页使用）
│   ├── members.yml                 # 团队成员数据（分组、姓名、照片、籍贯、研究方向、邮箱、简介）
│   └── publications.yml            # 四类成果数据：papers / projects / faculty_papers / patents / software
├── _includes/
│   ├── header.html                 # 页头：logo「具身智能研究中心」+ 导航（首页/成果/关于）
│   ├── footer.html                 # 页脚：© 2026 具身智能研究中心
│   ├── members_section.html        # 团队成员区：一人一行（左图右文+仅教师细金边+右侧点赞）
│   ├── member_likes.html           # 点赞按钮（只有红心，无文字、无数字）
│   ├── member_likes_assets.html    # 点赞模块 CSS+JS（普通飘心 / 已发表论文香槟金特效 / 张欢专属烟花）
│   ├── student_spotlight.html      # 关于页「学生风采」喜报式荣誉墙模块（papers + software + members 自动匹配）
│   └── research_in_action.html     # 关于页「科研现场」3 秒循环视频模块
├── _layouts/default.html           # 默认布局（CSS 链接带 ?v= 版本参数，见「踩坑」）
├── index.html                      # 首页：hero + 中心简介 + 研究方向卡片 + 最新成果 + 合作入口
├── about.html                      # 关于我们：简介、研究方向、团队成员、学生风采、科研现场
├── publications.html               # 科研成果页：搜索框 + 最新成果推送 + 论文 / 专利 / 项目 / 软著（可折叠）
├── research.html                   # 研究方向总览
├── research/*.html                 # 各方向详情页
├── assets/
│   ├── css/style.css               # 全站样式（含首页/成果页新版视觉、成员列表与教师细金边）
│   ├── images/members/*.jpg        # 23 位成员照片（3:4 竖版，宽约 285–400px）
│   ├── papers/*.pdf                # 成果页可下载的论文 PDF
│   ├── event-camera-*.jpg          # 「科研现场」视频封面图
│   └── videos/*.mp4                # 「科研现场」两段 3 秒循环视频 + 首页方向演示两段视频
├── projects/                       # 项目介绍页（index.html）+（目前为空的数据/代码目录）
│   ├── event_camera/UAV-Tracking-System/index.html
│   └── tactile_sensing/{friction-detection,magnetic-sensor,mambavision-tactile}/index.html
├── _site/                          # Jekyll 构建产物（已 gitignore，不要提交）
└── .gitignore                      # _site/、*.exe、data/ 等
```

### 模块开关（`_config.yml`）
```yaml
features:
  member_likes: true        # 设为 false 可整体隐藏点赞模块（按钮、样式、脚本全部消失，无需删代码）
  student_spotlight: true   # 设为 false 隐藏关于页「学生风采」模块
  research_in_action: true  # 设为 false 隐藏关于页「科研现场」视频模块
```

### 团队成员数据字段（`_data/members.yml`）
```yaml
groups:
  - title: "教师"
    title_en: "Faculty"
    members:
      - name: "胡立华"
        photo: "hulihua.jpg"       # 对应 assets/images/members/ 下的文件名
        origin: "山西忻州"          # 籍贯（可选）
        role: "教授 · 博士生导师"    # 职称/年级
        research: "三维视觉、姿态估计、特征匹配"
        emails:
          - "hlh@tyust.edu.cn"
        bio: "……"                  # 可选，折叠显示（「更多介绍」）
        special_like: true         # 可选：点击点赞时触发炫酷烟花特效（外观与他人一致）
```

成员分组：教师 5 人（胡立华、余淼、姚晓玲、牛雪莹、崔红艳）、博士研究生 2 人（何永强、张欢）、硕士研究生 14 人（尹荣荣、石凯志、范成龙、白浪、付明源、闫智超、郝利刚、姚月云、李晨雪、高蕾、龚晓杰、李佳慧、要嘉宁、宋宇坤）、本科生 1 人（吕睿）。

### 研究方向与项目（`_data/research.yml`）
- 方向：触觉感知 Tactile Sensing、姿态估计 Pose Estimation、事件相机 Event Camera
- 项目：`projects` 下每项包含 `name`、`url`、`homepage_description`
  - 触觉感知：触觉摩擦检测、磁触觉传感器、MambaVision触觉识别
  - 事件相机：无人机追踪系统

---

## 三、已完成内容（按时间线）

1. **建站与部署**：Jekyll + GitHub Pages，配置 `baseurl: "/TYUST-EmbodiedAI"`，修正用户名拼写（`hulihuitgit` → `hulihuagit`），移除测试占位项目（test1/test2）和 `CrowdCounting-P2PNet-main`。
2. **首页与导航**：移除导航栏「研究 Research」；首页改为列表式（方向名+描述+项目列表）。
3. **项目页面**：
   - 无人机追踪系统：上传项目代码 → 大文件放 GitHub Releases → 项目详情页（hero + 下载按钮）→ 按要求隐藏代码、只保留介绍页。
   - 触觉感知三个项目（触觉摩擦检测、磁触觉传感器、MambaVision触觉识别）：代码按原始目录结构上传 → 后按要求全部隐藏，仅留项目介绍页与数据集下载链接。**项目作者姓名不在网站显示**。
   - 数据集：触觉摩擦检测（Releases，23MB zip）、磁触觉传感器（Releases，115MB zip）、MambaVision（百度网盘，提取码见下）。
4. **更名与去标识**：全站改为「具身智能研究中心 / Embodied Intelligence Research Center」，移除「太原科技大学」及英文相关文字。
5. **团队成员模块**（关于页）：从飞书汇总页读取 20 位成员资料与照片，按教师/博士/硕士分组展示；后改为**统一一人一行、左图右文、3:4 竖版照片**（桌面 96×128、手机 72×96），点赞红心固定在行尾右侧。
6. **点赞模块**：红心按钮（无文字、无数字）；普通成员点击后红心短暂变红并飘出小心心，约 0.5 秒自动恢复默认（无需二次点击取消）；**张欢**按钮外观与其他人完全一致，但点击触发全屏烟花/星形/心形粒子、Emoji 飘浮与光晕特效；点赞状态不再持久化保存。
7. **声望值模块**：曾按「被引×10 + 浏览×1 + 点赞×3」做了一版，后按用户要求**整体删除**（模板、样式、脚本、`_data/prestige.yml` 均已移除）。
8. **信息修正**：姚晓玲（山西忻州）、付明源（山东威海）；新增成员高蕾、龚晓杰、李佳慧、要嘉宁、宋宇坤；飞书里龚晓杰邮箱多了一个空格，已按 `gongxiaojie@tyust.edu.cn` 录入。
9. **历史关键提交**（由旧到新）：
   - `75ef184` 首页/导航/项目整理 + 无人机追踪系统（不含大文件）
   - `69f0433` 项目页下载链接；`d77ee6c` 项目页 redesigned
   - `2bc707c` 触觉感知两个项目；`23b2544`/`522bcbe`/`35aa676`/`990dab5` MambaVision 项目（目录结构对齐、数据集名称修正、恢复页面）
   - `be87c9f`、`7340840` 隐藏项目代码
   - `4c541fa` 更名 + 去 TYUST 标识 + 成员/点赞/声望值模块
   - `fb69deb` 成员照片、5 位新成员、删除声望值、简化点赞按钮
   - `9408e16` 一人一行排版 + 3:4 照片 + 点赞点击后自动恢复 + CSS 版本参数
   - `ea8a88e` 付明源籍贯（经 GitHub API 提交）
10. **2026-12-24 更新**：全站「组织」改为「团队」；新增教师余淼、本科生吕睿（含飞书照片）；首页改为数据驱动的丰富版式（hero、中心简介、研究方向卡片、最新成果、合作入口）；成果页上线 `_data/publications.yml` 与 3 篇论文（范成龙、尹荣荣、付明源），PDF 存于 `assets/papers/`；成果页作者字体统一；成员卡片按 `_data/publications.yml` 自动匹配，以克制的细金边/竖线区分教师与有成果学生，有成果学生另配香槟金点赞特效（曾尝试「成果光荣榜」飞屏模块，因过于浮夸已整体取消）。
11. **2026-12-25 更新**：成果页按「项目 / 论文 / 专利 / 软著」四栏重构，新增胡立华、余淼、姚晓玲三位老师的项目 22 项、教师论文 62 篇、专利 4 项、软著 1 项；`_data/publications.yml` 扩充为 `papers`（首页最新成果）、`projects`、`faculty_papers`、`patents`、`software` 五个顶层键。
12. **2026-12-25 二次更新**：学生三条论文补 `owner` 字段，论文总表与教师条目格式统一；原「代表性成果」卡片改名「最新成果推送」并移至成果页开头；页尾新增「学生风采」（照片 + 成果）与「科研现场」（替代「项目剪影」命名），两者可在 `_config.yml` 中独立开关。
13. **2026-12-25 三次更新**：项目条目移除经费金额与「在研 / 已结题 / 资助期满」状态标签；「科研现场」的两段 22 MB 视频改为视频截帧图片（约 0.47 MB），加快页面加载与 Pages 部署。
14. **2026-12-25 四次更新**：「学生风采」与「科研现场」从成果页迁至「关于」页末尾并拆为独立 include；「学生风采」改为克制的光荣榜式设计（深蓝酒红渐变 + 细金边 + 静态金环头像与星标，无飞屏/循环动画）；「科研现场」恢复视频但裁为 3 秒静音循环（640px 宽，两段共约 245 KB），配文改为「事件相机课题组的同学们正在认真投入地采集数据」。
15. **2026-12-25 五次更新**：成果页板块顺序改为论文 / 专利 / 项目 / 软著，项目改按年份倒序排列（不再按人分组），删除全部教研项目（保留 16 项科研项目）；四项均加「收起 / 展开」折叠按钮；移除页面全部统计数字；新增顶部多关键词搜索；「关于」页删除联系方式；「学生风采」改为暖红鎏金喜报风格，照片改为 3:4 竖版完整展示不再裁脸。
16. **2026-12-25 六次更新**：关于页成员与学生风采间加分割线；「最新成果推送」改为滑窗并自动收录最新一年（2026）教师与学生论文；删除「校青年基金」「校博士启动基金」等无具体名称项目，无日期项目年份留空；删除全部论文 `note` 备注（CCF/SCI/作者排序/DOI 括注）；依据牛雪莹老师提供的简介与两篇 PDF 新增其 2026 年山西省自然科学基金青年项目、2 篇 2026 年论文及 PDF，并将 62172293 项目归属补上牛雪莹。
17. **2026-12-25 七次更新**：取消有成果学生（尹荣荣、范成龙、付明源）卡片的金蓝竖线与扫光特殊边框，学生卡片统一为普通样式；教师卡片细金边与有成果学生的香槟金点赞特效保留。
18. **2026-12-25 八次更新**：首页研究方向改为触觉感知、动态视觉、姿态估计、运动规划、三维感知五项，代表项目支持 `media` 字段展示图片/循环视频，嵌入磁触觉物体识别演示与无人机追踪系统演示（7–12s 裁剪）；新增教师胡建华（排在胡立华之后）及其 28 篇论文、15 件发明专利；录入 4 份 2026 年软著登记证书。
19. **2026-12-25 九次更新**：首页研究方向改为每个方向独占一行，配图/视频缩小并置于对应代表项目右侧，字放大；MambaVision 触觉识别配两张视觉/ tactile 输入与 Query 图；无人机追踪视频仅保留下半截；姿态估计/运动规划/三维感知暂不写代表项目；新增白浪「磁滑移触觉传感器数据采集与三维可视化系统 V1.0」软著（2026SR0622412）；「学生风采」扩展到有软著的学生并按含金量与成果数量排序。

---

## 四、踩过的坑与注意事项

### 1. 大文件导致 push 失败
- 152MB 的 `.exe` 和 6470 个 `data/` 图片文件曾进入 git 提交，导致 `git push` 超时 / HTTP 408。
- 解决：`.gitignore` 加入 `*.exe`、`data/`；大文件放 **GitHub Releases**（单文件上限约 2GB）；若大文件已进历史，需要 `git reset --soft origin/main` 重新整理提交并 `git push --force`（重写历史清除大对象）。

### 2. Liquid 无限递归
- 在 HTML 注释里写了 `{% include members_section.html %}`，Liquid 仍会执行它导致 `SystemStackError: stack level too deep`。
- 规则：**注释中不要写真实 Liquid 标签**。

### 3. GitHub Pages 静态资源缓存
- 修改 CSS 后访客可能仍用旧样式（照片撑爆卡片）。
- 解决：`_layouts/default.html` 里 CSS 链接加版本号：`style.css?v=20261225a`，每次改样式记得更新版本号。

### 4. 代理 / 网络
- git 全局 proxy 配置的 `127.0.0.1:7890` 可能失效；Clash Verge 实际端口会变（曾为 `7897`）。
- 可用：`git -c http.proxy=http://127.0.0.1:7897 -c https.proxy=http://127.0.0.1:7897 push`
- 代理未开时 `github.com` 直连会 reset，但 `api.github.com` 可能仍可直连：可用 GitHub API（Contents/Git Data API）提交改动；之后本地 `git fetch` + `git reset --hard origin/main` 同步（远端生成的 commit SHA 可能和本地不同，但 tree 内容一致）。

### 5. 上传 Releases / 接口调用
- 环境没有 `gh` CLI；用 `curl.exe` + GitHub REST API：
  - 创建 release：`POST /repos/{owner}/{repo}/releases`
  - 上传 asset：`POST https://uploads.github.com/repos/{owner}/{repo}/releases/{id}/assets?name=...`，`-H "Content-Type: application/octet-stream" --data-binary "@file"`
- PowerShell 里 `curl` 是 `Invoke-WebRequest` 的别名，要写 `curl.exe`。

### 6. 飞书资料获取
- 飞书 wiki 需登录，`curl` 直接抓取会 401/跳登录页；让用户在浏览器登录后，用内置浏览器读取页面文本与图片。
- 飞书文档图片（`internal-api-drive-stream` / `blob:`）在页面内 `fetch(..., {credentials:'include'})` 可拿到；曾用「注入 overlay 显示图片 → 浏览器截图 → PIL 裁剪并缩放」导出 20 张成员照片。

### 7. 控制台中文乱码
- PowerShell 输出中文通常乱码（GBK），是显示问题；文件本身是 UTF-8，正常。

### 8. Jekyll 改动配置需重启
- 修改 `_config.yml` 后 `jekyll serve` 不会热更新，需重启；修改其它文件会自动 regenerates。

---

## 五、常见操作

### 本地运行

```bash
# 首次使用：安装依赖（只需执行一次）
gem install bundler jekyll

# 本地预览（自动热更新）
bundle exec jekyll serve

# 构建检查
bundle exec jekyll build
```

### 部署

推送到 GitHub 仓库 `hulihuagit/TYUST-EmbodiedAI` 的 `main` 分支即可自动部署（GitHub Pages 约 1～2 分钟后更新）。

```bash
# 提交与推送（代理端口以实际为准，如 7897）
git add -A && git commit -m "msg"
git -c http.proxy=http://127.0.0.1:7897 -c https.proxy=http://127.0.0.1:7897 push
```

- **新增/修改项目**：编辑 `_data/research.yml`，在对应方向的 `projects` 下加 `name`、`url`（形如 `/TYUST-EmbodiedAI/projects/<direction>/<slug>/`）、`homepage_description`；若要展示图片或视频，加 `media: { type: "video" 或 "image", src: "/TYUST-EmbodiedAI/assets/videos/xxx.mp4", caption: "说明" }`；在 `projects/<direction>/<slug>/index.html` 写项目页（含 hero、按钮、简介等）。
- **新增/修改成员**：编辑 `_data/members.yml`；照片放入 `assets/images/members/`，建议 3:4 竖版、宽约 400px、JPG。
- **新增/修改研究方向**：编辑 `_data/research.yml` 的 `directions`。
- **新增/修改科研成果**：编辑 `_data/publications.yml`：
  - `spotlight_students`：关于页「学生风采」展示顺序，按含金量高、成果多的学生靠前排列，可包含有论文或软著的学生；
  - `papers`：中心学生最新论文（首页「最新成果」、成果页「最新成果推送」、关于页「学生风采」、成员点赞特效依赖此键），`owner` 用于论文总表归属标签及学生风采匹配，`members` 列出全部参与成员用于小标签展示，PDF 放入 `assets/papers/`，可用 `home_priority` 调整排序；
  - `projects` / `faculty_papers` / `patents` / `software`：项目、教师论文、专利、软著，成果页按数据文件中的顺序与年份渲染；项目请保持按 `year`（起始年份）倒序排列，`year` 留空的项目排在最后且年份处留空；最新一年（取全量论文最大年份）教师与学生的论文自动进入成果页顶部滑窗，无需额外配置；`note` 字段已不再渲染。
  > 旧版说明（已废弃，仅作历史记录）：早期成果页只有静态占位，原方式是「编辑 `publications.html`，参考模板添加论文条目」。现在成果页已改为数据驱动，`publications.html` 只负责渲染，新增论文请改 `_data/publications.yml`，不要再直接在 `publications.html` 里增删条目。

---

## 六、下载资源记录（GitHub Releases / 网盘）

| 项目 | 资源 | 大小 | 位置 |
|------|------|------|------|
| 无人机追踪系统 | UAV-Tracking-System.exe | 145MB | Releases tag `v1.0` |
| 无人机追踪系统 | data.tar.gz | 428MB | Releases tag `v1.0` |
| 触觉摩擦检测 | friction-detection-dataset.zip | 23MB | Releases tag `friction-detection-v1.0` |
| 磁触觉传感器 | magnetic-sensor-raw-dataset.zip | 115MB | Releases tag `magnetic-sensor-v1.0` |
| MambaVision触觉识别 | 数据集 | — | 百度网盘 https://pan.baidu.com/s/1h2CGqVUyBnSIP2jxkEkblA?pwd=f1k8 提取码 `f1k8` |

下载前缀：`https://github.com/hulihuagit/TYUST-EmbodiedAI/releases/download/<tag>/<filename>`

---

## 七、安全提醒
- 仓库内不要写入 GitHub token 等凭证；此前使用过的 token 已多次暴露，建议到 GitHub 设置中撤销并重新生成。
