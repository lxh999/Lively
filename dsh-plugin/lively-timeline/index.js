/**
 * lively-timeline — host half.
 *
 * Lively 的共享时间轴与语聊现在由 DSH 承担对话入口。Lively 自己不再开浏览器
 * 窗口，只在 127.0.0.1:5003 上提供纯 API（/events、/talk、/voicechat）。
 * 这个插件把那些端点代理到 DSH 的 /api/lively 前缀下，client 半（client.js）
 * 在右侧栏长出「时间轴」页、在输入框工具行长出语聊按钮。
 *
 * 代理而不是让浏览器直连 5003：DSH 页面跑在 3080，跨源请求会被 CORS/混合内容
 * 挡掉；而且代理层能统一加超时与错误语义，client 侧只面对一个源。
 *
 * 另外给 DSH 的模型（主脑）注册这些工具，让它真正"明白"Lively：
 *   - lively_status   ：在线状态 + 分支忙闲 + 语聊状态
 *   - lively_timeline ：最近事件（正序 + 墙钟时间，默认滤掉屏幕噪声）
 *   - lively_see      ：直接取 Lively 30fps 实时画面帧（主脑亲眼看）
 *   - lively_act      ：主脑直连桌面/开发板 HID 执行批量动作（不经工人 LLM）
 *   - lively_delegate ：派活给工人（auto 优先）
 */
import { defineTool } from '@deepseek-ai/dsh-tools'

import os from 'node:os'
import fs from 'node:fs/promises'
import path from 'node:path'

export const name = 'lively-timeline'
export const inject = ['webServer', 'tools']

const LIVELY = process.env.LIVELY_URL || 'http://127.0.0.1:5003'
const TIMEOUT_MS = 4000

// 2026-12-27: lively_see 只保留最新一帧进模型上下文。
// 每次取到新帧后，把会话里所有更老的 lively 帧（tool/result 里的 image block）
// 通过官方 image/offload 事件标记为 offloaded（渲染为占位文本），避免历史截图
// 无限堆积导致：① pi-ai 路由 20MB 图片字节预算超限（IMAGE_OFFLOAD_REQUIRED 报错）
// ② 每轮 30+ 张图重新视觉编码（media_ms≈3s）③ 挤爆 KV 缓存引发 30s+ 全量重读。
// 卸载决策与 dsh-compaction-image-offload 完全同机制（session.append("image/offload", {targets})），
// 只是由本插件在"取到新帧"这一刻主动触发，而不是等请求超限后被动触发。
//
// 时序说明：execute 内部扫描时，本次 lively_see 的工具结果尚未落盘
//（settlement.commit 在 execute 返回后才 append tool/result），所以扫描到的
// tool/result 全部是历史帧——全部卸载，本次帧随后落盘成为上下文里唯一保留帧。

/**
 * 把会话里所有历史 lively 帧标记 offload（本次帧尚未落盘，扫描到的全是历史帧）。
 * 机制与官方 dsh-compaction-image-offload 完全一致：session.append("image/offload", {targets})，
 * targets = [{seq, imageIndexes}]。imageIndexes 是消息内深度优先的图片序号（含已 offload 的）。
 *
 * 幂等：已 offload 的图不再重复计入 targets（避免 projection 抛 "already offloaded"）。
 */
function offloadOlderFrames(exec, _freshAttachmentId) {
  try {
    const session = exec && exec.agent && exec.agent.session
    if (!session || typeof session.append !== 'function') return
    const nodes = session.surface && session.surface.nodes
    if (!Array.isArray(nodes) || nodes.length === 0) return

    // 收集所有含未 offload image block 的 tool/result 事件（按模型请求顺序 = surface 顺序）。
    const candidates = []
    for (const seq of nodes) {
      const event = session.eventAt(seq)
      if (!event || event.type !== 'tool/result') continue
      const message = session.deriveEventMessage(event)
      if (!message || !Array.isArray(message.content)) continue
      let imageIndex = 0
      const freshIdx = []
      const visit = (blocks) => {
        for (const block of blocks) {
          if (block && block.type === 'image') {
            if (block.offloaded !== true) freshIdx.push(imageIndex)
            imageIndex += 1
          }
        }
      }
      visit(message.content)
      if (freshIdx.length > 0) candidates.push({ seq, imageIndexes: freshIdx })
    }
    if (candidates.length === 0) return

    // 全部历史帧卸载（本次帧未落盘，落盘后成为唯一保留帧）。
    session.append('image/offload', { targets: candidates })
  } catch (_e) {
    // 卸载失败不阻塞取帧本身（模型仍能看到当前帧，只是历史帧可能多留一轮）。
  }
}

const json = (res, code, body) => {
  const s = JSON.stringify(body)
  res.writeHead(code, {
    'content-type': 'application/json; charset=utf-8',
    'cache-control': 'no-store',
    'content-length': Buffer.byteLength(s),
  })
  res.end(s)
}

/** GET 代理：透传查询串，把 Lively 的 JSON 原样带回。 */
async function proxyGet(path, query, res) {
  const url = LIVELY + path + (query ? '?' + query : '')
  try {
    const r = await fetch(url, { signal: AbortSignal.timeout(TIMEOUT_MS) })
    const text = await r.text()
    res.writeHead(r.status, {
      'content-type': r.headers.get('content-type') || 'application/json; charset=utf-8',
      'cache-control': 'no-store',
    })
    res.end(text)
  } catch (e) {
    json(res, 502, { error: 'lively unreachable: ' + String(e.message || e) })
  }
}

/** POST 代理：把请求体原样转发（/talk 收纯文本或 JSON，/voicechat 收空体）。 */
async function proxyPost(path, req, res) {
  const chunks = []
  for await (const c of req) chunks.push(c)
  const body = Buffer.concat(chunks)
  try {
    const r = await fetch(LIVELY + path, {
      method: 'POST',
      body: body.length ? body : undefined,
      headers: { 'content-type': req.headers['content-type'] || 'text/plain' },
      signal: AbortSignal.timeout(TIMEOUT_MS),
    })
    const text = await r.text()
    res.writeHead(r.status, {
      'content-type': r.headers.get('content-type') || 'application/json; charset=utf-8',
      'cache-control': 'no-store',
    })
    res.end(text)
  } catch (e) {
    json(res, 502, { error: 'lively unreachable: ' + String(e.message || e) })
  }
}

async function handle(req, res) {
  const url = new URL(req.url, 'http://localhost')
  const p = url.pathname.replace(/^\/api\/lively/, '') || '/'

  if (req.method === 'GET') {
    if (p === '/events') return proxyGet('/events', url.searchParams.toString(), res)
    if (p === '/health') return proxyGet('/health', '', res)
    return json(res, 404, { error: 'unknown path' })
  }
  if (req.method === 'POST') {
    if (p === '/talk') return proxyPost('/talk', req, res)
    if (p === '/voicechat') return proxyPost('/voicechat', req, res)
    if (p === '/broadcast') return proxyPost('/broadcast', req, res)
    return json(res, 404, { error: 'unknown path' })
  }
  json(res, 405, { error: 'method not allowed' })
}

// ---------------------------------------------------------------------------
// tools for the DSH model (the brain): status / timeline / delegate
// ---------------------------------------------------------------------------

async function skyGet(path) {
  const r = await fetch(LIVELY + path, { signal: AbortSignal.timeout(TIMEOUT_MS) })
  return r.json()
}

// 2026-12-28 游戏快环驾驶模式：DSH 慢脑只下策略，Lively FastLoop（L1 VLM）+ ROI 反射（L0）看屏动手。
// 用户在 DSH 发插话时不再打断 DSH 主回合，而是旁路直达 :5003/fastloop（毫秒级生效）。
let gameDrive = { active: false, goal: '', policy: '', scope: 'tft', startedAt: 0 }

// 2026-12-28: root-caused the lively_play timeout (board probe/write held _BOARD_LOCK for
// the full consume-confirm timeout when the board lagged, freezing /fastloop 6s+). Fixed in
// Lively executor_desktop.py, so control ops now answer in ms. Default back to an honest 8s
// (still far above the measured ~125ms worst case); lively_play passes an explicit 10s because
// its first call may resolve the model name over HTTP.
async function postFastLoop(body, timeoutMs = 8000) {
  const r = await fetch(LIVELY + '/fastloop', {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(timeoutMs),
  })
  return r.json()
}

const DRIVE_STOP_RE = /(停止游戏|别玩了|别动鼠标|先停一下|停下来|暂停游戏)/
const DRIVE_ACT_RE = /(点|按|卖|买|刷新|搜|D牌|d牌|移动|拖|换|拿|放|合成|升级|经验|装备|棋子|羁绊|站位|确认|取消|返回|关闭|打开|右键|双击|连点|鼠标|屏幕|左上|右上|左下|右下)/

function registerTools(ctx) {
  ctx.tools.register(defineTool({
    name: 'lively_status',
    description: 'Lively live status: whether the bridge is online, which worker branches are busy (brain/execution/agent), voice-chat state, and capture fps. Call this before answering "is it running / what is it doing".',
    parameters: {},
    output: { schema: { type: 'string' }, render: (_a, v) => [{ type: 'text', text: String(v) }] },
    async execute() {
      try {
        const d = await skyGet('/events?limit=1')
        const st = d.status || {}
        const branches = st.branches || {}
        const busy = Object.entries(branches).filter(([, b]) => b && b.busy).map(([n]) => n)
        const vc = st.voicechat || {}
        const perc = st.perception || {}
        return [
          'online: ' + (d.ok !== false),
          'branches busy: ' + (busy.length ? busy.join(', ') : 'none'),
          'voicechat: ' + (vc.active ? 'active' : 'off') + (vc.muted ? ' (muted)' : ''),
          'capture fps: ' + (perc.fps != null ? Math.round(perc.fps) : '?'),
        ].join('\n')
      } catch (e) {
        return 'Lively unreachable: ' + String(e.message || e)
      }
    },
  }))

  ctx.tools.register(defineTool({
    name: 'lively_timeline',
    description: 'Read recent Lively shared timeline events in chronological order (OLDEST first at top, NEWEST last at bottom), with wall-clock HH:MM:SS timestamps. Screen diff=0 noise is excluded by default (pass kind="screen" to see it). Use this to read worker task-done notes and action results.',
    parameters: {
      kind: { type: 'string', description: 'Optional event kind filter: note | action | action_result | user_speech | reply | thought | screen. Omit to get all non-screen events.' },
      limit: { type: 'number', description: 'Max events to return, default 20' },
    },
    output: { schema: { type: 'string' }, render: (_a, v) => [{ type: 'text', text: String(v) }] },
    async execute(args) {
      const kind = String(args.kind || '').trim()
      const limit = Math.max(1, Math.min(100, Number(args.limit) || 20))
      try {
        const d = await skyGet('/events?limit=' + (limit * 3))
        const nowMono = typeof d.now_mono === 'number' ? d.now_mono : null
        const nowWall = Date.now()
        let events = d.events || []
        if (kind) {
          events = events.filter((e) => e.kind === kind)
        } else {
          events = events.filter((e) => e.kind !== 'screen')
        }
        events = events.slice(-limit)
        if (!events.length) return kind ? `没有 ${kind} 事件。` : '时间轴暂无事件（已滤掉屏幕 diff 噪声）。'
        const lines = events.map((e) => {
          let ts = ''
          if (nowMono != null && typeof e.t === 'number') {
            const wallMs = nowWall - (nowMono - e.t) * 1000
            ts = new Date(wallMs + 8 * 3600 * 1000).toISOString().slice(11, 19)
          }
          const data = e.data || {}
          const who = data.worker ? `(${data.worker}) ` : ''
          let body = ''
          if (e.kind === 'user_speech') {
            body = data.text || ''
            // frame_anchor: the frame on screen when the user STARTED speaking. Lets the model resolve deictic references like "把这个移到右边" — "这个" refers to what was on screen at that moment. Rendered as a compact tag so the model can see it without extra tool calls.
            const fa = data.frame_anchor
            if (fa && typeof fa === 'object') {
              const ageMs = (nowWall - (nowMono != null && typeof fa.frame_ts === 'number' ? nowWall - (nowMono - fa.frame_ts) * 1000 : nowWall)) | 0
              body += ` [frame_anchor ts=${fa.frame_ts != null ? Number(fa.frame_ts).toFixed(3) : '?'}${ageMs >= 0 && ageMs < 60000 ? `, ${ageMs}ms ago` : ''}]`
            }
          } else if (e.kind === 'reply') body = data.text || ''
          else if (e.kind === 'thought') body = data.text || data.advice || ''
          else if (e.kind === 'action') body = who + (data.do || '') + ' ' + JSON.stringify(data.args || {})
          else if (e.kind === 'action_result') body = who + (data.ok ? 'ok' : 'fail') + ': ' + (data.why || '')
          else if (e.kind === 'note') body = who + (data.why || data.text || JSON.stringify(data))
          else if (e.kind === 'screen') body = 'diff=' + (data.diff != null ? Number(data.diff).toFixed(4) : '?')
          else body = JSON.stringify(data).slice(0, 400)
          if (body.length > 800) body = body.slice(0, 800) + '…'
          return `${ts ? '[' + ts + '] ' : ''}[${e.kind}] ${body}`
        })
        return `（以下按时间正序：第一行最旧，最后一行最新）\n` + lines.join('\n')
      } catch (e) {
        return 'Lively unreachable: ' + String(e.message || e)
      }
    },
  }))

  ctx.tools.register(defineTool({
    name: 'lively_broadcast',
    description: 'Turn Lively voice broadcast (TTS) on or off. Off = replies stay text-only, skipping the whole speech-synthesis latency. Call this when the user asks to mute/unmute the voice, or to stop/start speaking replies aloud.',
    parameters: {
      on: { type: 'boolean', description: 'true = speak replies aloud, false = text-only. Omit to toggle.' },
    },
    output: { schema: { type: 'string' }, render: (_a, v) => [{ type: 'text', text: String(v) }] },
    async execute(args) {
      const on = args.on
      const body = on === undefined ? '' : JSON.stringify({ on: !!on })
      try {
        const r = await fetch(LIVELY + '/broadcast', {
          method: 'POST',
          body: body || undefined,
          headers: { 'content-type': 'application/json' },
          signal: AbortSignal.timeout(TIMEOUT_MS),
        })
        const d = await r.json()
        const state = d && d.broadcast != null ? d.broadcast : (d && d.status && d.status.broadcast)
        return state == null ? '播报开关已切换，但状态未知。' : (state ? '播报已开启（回复会语音播报）。' : '播报已关闭（回复只出文字，省掉语音合成延迟）。')
      } catch (e) {
        return '切换失败，Lively 不可达：' + String(e.message || e)
      }
    },
  }))

  ctx.tools.register(defineTool({
    name: 'lively_see',
    description: 'Capture the current live screen frame directly from Lively 30fps perception stream and return it as an image. Much faster and more reliable than writing your own screenshot script. Use together with lively_act for real-time games (TFT / League) or any task where you want to drive directly without delegating to a worker.',
    parameters: {},
    output: {
      schema: {
        type: 'object',
        additionalProperties: false,
        properties: {
          text: { type: 'string', required: true },
          image: {
            type: 'object',
            additionalProperties: false,
            properties: {
              attachmentId: { type: 'string', required: true },
              mediaType: { type: 'string', required: true, enum: ['image/jpeg', 'image/png', 'image/webp', 'image/gif'] },
              bytes: { type: 'integer', required: true },
              width: { type: 'integer', required: true },
              height: { type: 'integer', required: true },
              name: { type: 'string' },
              originalDimensions: {
                type: 'object',
                additionalProperties: false,
                properties: {
                  width: { type: 'integer', required: true },
                  height: { type: 'integer', required: true },
                },
              },
            },
          },
        },
      },
      render: (_a, v) => v.image
        ? [{ type: 'text', text: String(v.text) }, { type: 'image', attachment: { ...v.image } }]
        : [{ type: 'text', text: String(v.text) }],
    },
    async execute(_args, exec) {
      let r
      try {
        r = await fetch(LIVELY + '/frame', { signal: AbortSignal.timeout(8000) })
      } catch (e) {
        return { text: '获取 Lively 实时帧失败（Lively 不可达或未重启到新版）：' + String(e.message || e) }
      }
      if (!r.ok) {
        const t = await r.text().catch(() => '')
        return { text: `获取 Lively 实时帧失败：HTTP ${r.status} ${t.slice(0, 200)}（若 Lively 正在重启，请稍等 2 秒重试）` }
      }
      const buf = Buffer.from(await r.arrayBuffer())
      const screenW = Number(r.headers.get('x-screen-width')) || 2560
      const screenH = Number(r.headers.get('x-screen-height')) || 1440
      const ageMs = r.headers.get('x-frame-age-ms') || '?'
      const baseText = `Lively 30fps 实时画面帧（帧龄 ${ageMs}ms），物理屏幕分辨率 ${screenW}x${screenH}。`
      const attachments = ctx.get('attachments')
      if (attachments) {
        try {
          const ref = await attachments.saveImage({ data: buf, mediaType: 'image/jpeg', name: 'lively_live.jpg' })
          const img = {
            attachmentId: ref.attachmentId,
            mediaType: ref.mediaType || 'image/jpeg',
            bytes: ref.bytes || buf.length,
            width: ref.width || screenW,
            height: ref.height || screenH,
            ...(ref.name ? { name: ref.name } : {}),
            ...(ref.originalDimensions ? { originalDimensions: ref.originalDimensions } : {}),
          }
          let scaleNote = `附图与物理屏 1:1（${img.width}x${img.height}），图上像素坐标可直接传给 lively_act。`
          if (img.originalDimensions || img.width !== screenW || img.height !== screenH) {
            const kx = (screenW / img.width).toFixed(4)
            const ky = (screenH / img.height).toFixed(4)
            scaleNote = `附图显示尺寸 ${img.width}x${img.height}，图上坐标乘 (${kx}, ${ky}) 换算成物理像素；给 lively_act 传 0~1 小数比例坐标（如 x:0.5）则完全不受缩放影响。`
          }
          // 取到新帧后，主动把会话里更老的 lively 帧标记 offload（只保留最新 SEE_KEEP_FRAMES 帧）。
          // 用官方 image/offload 事件机制，卸载后的图在后续请求里渲染为占位文本，不再进模型。
          offloadOlderFrames(exec, img.attachmentId)
          return { text: baseText + '\n' + scaleNote + '\n点击/拖拽/按键请直接用 lively_act（默认走开发板 USB HID 硬件透传，游戏前台不会被拦截）。', image: img }
        } catch (e) {
          // Fall through to temp file fallback below.
        }
      }
      try {
        const tmp = path.join(os.tmpdir(), 'lively_live_' + Date.now() + '.jpg')
        await fs.writeFile(tmp, buf)
        return { text: baseText + `\n（内嵌图片附件不可用，已存到本地文件：${tmp}，请用 read_image 读取该文件查看画面）` }
      } catch (e) {
        return { text: baseText + '（保存帧失败：' + String(e.message || e) + '）' }
      }
    },
  }))

  ctx.tools.register(defineTool({
    name: 'lively_act',
    description: 'Execute a batch of desktop actions IMMEDIATELY via Lively (mouse/keyboard via RK3588 USB HID). Prefer lively_play for real-time game loops instead of calling lively_see+lively_act repeatedly. TFT tips: sell unit = hover unit then key E (NEVER right-click to sell); refresh shop = key D; buy XP = key F. Use action=move to move cursor without clicking. Coordinates are physical pixels (2560x1440) OR 0~1 floats as screen fractions.',
    parameters: {
      actions: {
        type: 'array',
        required: true,
        description: 'List of action objects (max 30, executed in order). Supported shapes: {"action":"click","x":1280,"y":720,"button":"left"} (button optional: left/right/middle); {"action":"drag","x1":100,"y1":200,"x2":500,"y2":600,"button":"left"}; {"action":"move","x":1280,"y":720} (move cursor ONLY, never clicks); {"action":"key","keys":"space"} (or "e","d","f","enter", "esc", "tab", "alt", "ctrl+s", or list ["ctrl","s"]); {"action":"type","text":"hello"} (ASCII via board); {"action":"pause","secs":0.5} (fixed sleep 0..10s, use between click and screenshot check); {"action":"wait","max_ms":1000} (wait until screen changes or timeout); {"action":"activate_window","titles":["League"]} (usually NOT needed in game — do NOT alt-tab away from a foreground game unless explicitly asked).',
      },
    },
    output: { schema: { type: 'string' }, render: (_a, v) => [{ type: 'text', text: String(v) }] },
    async execute(args) {
      const actions = Array.isArray(args.actions) ? args.actions.slice(0, 30) : []
      if (!actions.length) return 'actions 不能为空。'
      try {
        const r = await fetch(LIVELY + '/act', {
          method: 'POST',
          headers: { 'content-type': 'application/json' },
          body: JSON.stringify({ actions }),
          signal: AbortSignal.timeout(60000),
        })
        const d = await r.json().catch(() => null)
        if (!d) return `执行接口异常：HTTP ${r.status}`
        const lines = (d.results || []).map((it, i) => {
          if (!it.action) return `#${i + 1} ${it.ok ? 'ok' : 'FAIL'}: ${it.why || ''}`
          const tag = it.via ? ` [${it.via}]` : ''
          return `#${i + 1} ${it.action} ${it.ok ? 'ok' : 'FAIL'}${tag}: ${it.why || ''}`
        })
        return `批量执行 ${d.ok ? '全部成功' : '存在失败项'}（${d.elapsed_ms || '?'}ms，共 ${d.count ?? lines.length} 步）：\n` + lines.join('\n')
      } catch (e) {
        return 'lively_act 调用失败（Lively 不可达或超时）：' + String(e.message || e)
      }
    },
  }))

  ctx.tools.register(defineTool({
    name: 'lively_delegate',
    description: 'Delegate a task to a Lively worker. All three workers (worker1/2/3) are agent-capable (desktop GUI + local tools + board HID passthrough), so prefer branch=auto and let Lively pick a free slot; execution/agent are legacy labels that just pin worker1/worker2. Use delegate for multi-step open-ended tasks or parallel chores; for tight real-time game loops (TFT rounds, buy/equip, positioning) it is faster to use lively_see + lively_act yourself.',
    parameters: {
      branch: { type: 'string', required: true, description: 'auto (recommended) | execution (pins worker1) | agent (pins worker2)' },
      task: { type: 'string', required: true, description: 'The task to carry out, in plain language' },
    },
    output: { schema: { type: 'string' }, render: (_a, v) => [{ type: 'text', text: String(v) }] },
    async execute(args) {
      const branch = String(args.branch || '').trim().toLowerCase()
      const task = String(args.task || '').trim()
      if (!task) return '需要 task（任务描述）。'
      // Map the legacy execution/agent labels onto the new worker slots; auto = let Lively pick.
      const slot = branch === 'execution' ? 'worker1' : branch === 'agent' ? 'worker2' : ''
      if (branch !== 'execution' && branch !== 'agent' && branch !== 'auto') return 'branch 必须是 execution、agent 或 auto。'
      try {
        const body = slot ? { text: task, source: 'bridge', branch: slot } : { text: task, source: 'bridge' }
        const r = await fetch(LIVELY + '/talk', {
          method: 'POST',
          body: JSON.stringify(body),
          headers: { 'content-type': 'application/json' },
          signal: AbortSignal.timeout(TIMEOUT_MS),
        })
        if (!r.ok) {
          const t = await r.text().catch(() => '')
          return `派活失败：HTTP ${r.status} ${t.slice(0, 120)}`
        }
        return `已成功提交给${slot ? '指定工人 ' + slot : 'Lively 自动分配的工人'}：${task.slice(0, 120)}\n注意：任务是异步执行的，不要立刻 sleep 干等；工人完成后会把结果写回时间轴（kind=note / action_result），你可以先干别的，稍后调 lively_timeline 查看最新几行（最后一行最新，已默认滤掉屏幕噪声）。`
      } catch (e) {
        return '派活失败，Lively 不可达：' + String(e.message || e)
      }
    },
  }))
  ctx.tools.register(defineTool({
    name: 'lively_play',
    description: 'Hand real-time game/screen driving to Lively FastLoop (a dedicated continuous vision-action fast loop that sees fresh frames itself and acts continuously (full-chain cycle from perception to HTTP dispatch median ~257ms at 640px when the 35B brain is idle (100% <500ms, ~3.5 cycles/s), and ~480ms median under heavy concurrent 35B thinking load (allow up to ~613ms); local geometric submit median ~1.2ms idle / ~19ms during loaded loop), plus ~50ms local reflexes). YOU are the slow strategist: set the goal and short policy ONCE here, then do NOT loop lively_see + lively_act yourself during real-time play (that causes 8-30s steps, KV cache eviction and mouse contention). User game insertions are automatically forwarded to the fast loop while play mode is active. Call lively_play again anytime to update goal/policy. Call lively_play_stop to hand control back / stop.\n\nS19 TFT (云顶之弈) 注意：绝不要用旧赛季「艾希+露露」（两张都是局内解锁卡）。当用户要求玩云顶时优先调用 skill(name=\"tft\") 获取最新手册。玩云顶优先用云顶驱动插件工具 tft_driver_control(op=\"set_lineup\", lineup=阵容key) 一键载入整套阵容玩法（已写进驱动 s19_comp_packs.json 与快环预设），配合 tft_driver_do（默认由云顶驱动 auto 主导且优先级高于快环（驱动自动运营时会停快环防抢鼠标与误买非体系牌））；本 lively_play 只用于切换快环参数或纯快环玩法（预设参数在 D:/workbuddy/2026-12-21-16-31-09/Lively/tft_coach/fastloop_presets.json）。\n默认六护卫贾克斯参数参考：\ngoal: \"云顶之弈S19实时微操手。只干3件事：1看到法球/金币球立刻R右键点球捡球(含战斗阶段)；2商店用C点买6护卫体系卡；3看到弹窗/就位接受/确认按钮用C点掉。严禁买经验(K f)、严禁刷新(K d)、严禁T拖拽、严禁K e卖牌；升级刷新/上场/装备/站位/海克斯全归主脑，你不碰。6护卫体系卡：贾克斯、内瑟斯、莉莉娅、凯南、奎桑提、蕾欧娜、萨勒芬妮。贾克斯主C、内瑟斯主坦。\"\npolicy: \"禁T拖拽/禁K e卖牌/严禁K f买经验与K d刷新(全归主脑)/禁其他字母键；弹窗确认用C点。捡球最优先：任何阶段蓝金灰球都R右键点球心(可R;R连捡两球)，有球先捡。买卡只买贾克斯/内瑟斯/莉莉娅/凯南/奎桑提/蕾欧娜/萨勒芬妮(C点卡面中部)，金币<20或备战席>=7格停买。严禁点棋盘空地/购买经验/刷新按钮，没事干输出N。选秀R右键点带弓/大剑棋子。海克斯三选一输出N等主脑。\"\nscope: \"tft\"',
    parameters: {
      goal: { type: 'string', required: true, description: 'Persistent objective for the real-time loop. For pure FastLoop TFT mode only; prefer driver tools tft_driver_* when driver-assisted play is desired. Keep under 280 chars.' },
      policy: { type: 'string', description: 'Short strategy hints for the loop (<=195 chars, hard truncated at 200). <=195 chars. Only used when explicitly running FastLoop without driver.' },
      scope: { type: 'string', description: 'Reflex rule scope tag, default "tft".' },
      interval_ms: { type: 'number', description: 'Target loop period in ms (default 150, minimum 100).' },
      image_max_side: { type: 'number', description: 'Screenshot max side in px (default 640, range 448-960; smaller = faster prefill).' },
      basalt_url: { type: 'string', description: 'Dedicated fast VLM engine URL (default http://127.0.0.1:8081, resident Qwen3.5-4B fast instance separate from the 35B slow brain).' },
    },
    output: { schema: { type: 'string' }, render: (_a, v) => [{ type: 'text', text: String(v) }] },
    async execute(args) {
      try {
        const goal = String(args.goal || '').slice(0, 300)
        if (!goal) return 'goal 不能为空'
        const policy = String(args.policy || '').slice(0, 200)
        const scope = String(args.scope || 'tft')
        const interval_ms = Math.max(100, Math.min(1000, Number(args.interval_ms) || 150))
        const r = await postFastLoop({
          op: 'start', goal, policy, scope, goal_locked: true, keep_alive: true,
          dry_run: false, think: false, max_tokens: 48, image_max_side: Math.max(448, Math.min(960, Number(args.image_max_side) || 640)),
          max_actions: 2, interval_ms, temperature: 0.1,
          basalt_url: String(args.basalt_url || 'http://127.0.0.1:8081').trim(),
        }, 10000)
        if (!r || r.ok === false) return '启动快环失败：' + JSON.stringify(r).slice(0, 200)
        gameDrive = { active: true, goal, policy, scope, startedAt: Date.now() }
        return `已进入快环驾驶模式（dry_run=false 实点已开启）：目标="${goal}"${policy ? '；策略="' + policy + '"' : ''}，周期预算 ${interval_ms}ms。\n` +
          `现在起由 Lively 快环独立看屏和键鼠操作。请注意：\n` +
          `1. 不要再用 lively_see + lively_act 一步步微操实时对局（会跟快环抢鼠标并把 7 万 token 会话拖慢 10s+/步）；\n` +
          `2. 用户在对话里发的游戏指令会自动旁路直达快环，你正常用文字回复用户即可，不必替用户再去点；\n` +
          `3. 需要调整打法就再调一次 lively_play 更新 goal/policy；用户喊停或你确认要结束实时驾驶时调 lively_play_stop。`
      } catch (e) {
        return 'lively_play 调用失败：' + String(e.message || e)
      }
    },
  }))

  ctx.tools.register(defineTool({
    name: 'lively_play_stop',
    description: 'Stop Lively FastLoop real-time driving (immediately aborts any in-flight fast VLM request and stops mouse/keyboard actions). Call this when the user asks to stop playing / stop moving the mouse, or before taking manual control yourself.',
    parameters: {},
    output: { schema: { type: 'string' }, render: (_a, v) => [{ type: 'text', text: String(v) }] },
    async execute() {
      gameDrive = { ...gameDrive, active: false }
      try {
        await postFastLoop({ op: 'estop' }, 3000)
        const r = await postFastLoop({ op: 'stop' }, 4000)
        return '已停止快环驾驶（鼠标/键盘动作已停，在途决策已作废）。' + (r && r.ok ? '' : '（引擎未在运行或已停）')
      } catch (e) {
        return '停止指令发送异常：' + String(e.message || e)
      }
    },
  }))

  ctx.tools.register(defineTool({
    name: 'lively_reflex',
    description: 'Manage L0 local visual reflex rules in FastLoop (pure local pixel/template matching, ~50ms reaction, zero LLM). Use mode="present" to click/act IMMEDIATELY when a specific UI area appears (e.g. confirm dialog). IMPORTANT: when adding a present rule without a template, the CURRENT screen ROI is captured as the template, so only call add while the target popup/button is actually visible on screen. ROI is [x0,y0,x1,y1] in 0~1 screen fractions. Once calibrated, a rule fires ONCE per appearance and only re-arms after the UI disappears.',
    parameters: {
      op: { type: 'string', required: true, description: '"add" | "remove" | "clear" | "list"' },
      name: { type: 'string', description: 'Rule name (required for add/remove)' },
      roi: { type: 'array', description: '[x0,y0,x1,y1] normalized 0~1 region (required for add)' },
      action: { type: 'object', additionalProperties: true, description: 'Single action, e.g. {"action":"click","x":0.55,"y":0.56} or {"action":"key","keys":"e"}' },
      actions: { type: 'array', items: { type: 'object', additionalProperties: true }, description: 'Optional multi-step action list (e.g. move then press e)' },
      mode: { type: 'string', description: '"present" (default, UI appears -> fire once) or "change" (ROI pixel change -> fire)' },
      cooldown_ms: { type: 'number', description: 'Min ms between fires, default 1500' },
      match_thresh: { type: 'number', description: 'Mean-abs-diff threshold (0-255 scale) for template match, default 22' },
      scope: { type: 'string', description: 'Rule scope tag (default "*"; active when matching current play scope)' },
    },
    output: { schema: { type: 'string' }, render: (_a, v) => [{ type: 'text', text: String(v) }] },
    async execute(args) {
      const op = String(args.op || 'list').toLowerCase()
      try {
        if (op === 'list') {
          const st = await fetch(LIVELY + '/fastloop', { signal: AbortSignal.timeout(3000) }).then((x) => x.json())
          return JSON.stringify({ rules: st.roi_reflex, recent_hits: st.roi_reflex_recent }, null, 1)
        }
        if (op === 'clear') {
          return JSON.stringify(await postFastLoop({ op: 'reflex_clear' }, 3000))
        }
        if (op === 'remove') {
          return JSON.stringify(await postFastLoop({ op: 'reflex_remove', name: args.name }, 3000))
        }
        if (op === 'add') {
          const rule = {
            name: args.name, roi: args.roi, mode: args.mode || 'present',
            action: args.action, actions: args.actions,
            cooldown_ms: args.cooldown_ms || 1500, match_thresh: args.match_thresh,
            scope: args.scope || '*',
          }
          return JSON.stringify(await postFastLoop({ op: 'reflex_add', rule }, 4000)) +
            '\n提示：present 规则已用当前屏幕该 ROI 画面标定；只有以后该区域变成这个画面才触发，变回其它画面自动复位待命。'
        }
        return 'op 必须是 add/remove/clear/list'
      } catch (e) {
        return 'lively_reflex 调用失败：' + String(e.message || e)
      }
    },
  }))

}

export function apply(ctx) {
  ctx.effect(() => ctx.webServer.register({
    kind: 'prefix',
    path: '/api/lively',
    handler: handle,
  }), 'lively-timeline: /api/lively routes')

  registerTools(ctx)

  // 2026-12-27: 用户插话立即打断当前模型生成（方案 B）。
  // 原行为：用户消息虽进 next-step 队列，但要等当前 LLM 流式吐完（实测 15-23s）才在下一步被消费。
  // 新行为：真人用户消息一入箱（或从 next-turn 提升到 next-step），立刻 agent.cancel(keepInbox:true)，
  // DSH 主循环会像手动“停止”后自动续跑一样，毫秒级重开一步领取新消息。末尾追加消息保留 KV 前缀缓存，
  // 配合 Lively coord standby 独占 basalt，重跑 prefill 只有末尾增量。不开第二个鼠标司机。
  // 默认关闭；如需开启插话打断恢复，设环境变量 DSH_STEER_INTERRUPT=1。
  if (process.env.DSH_STEER_INTERRUPT === '1') {
    const handledMsgIds = new Set()
    ctx.on('agent/inbox/inserted', ({ agent, message }) => {
      try {
        if (!agent || !message || message.id == null) return
        if (!message.source || message.source.kind !== 'user') return
        if (handledMsgIds.has(message.id)) return
        handledMsgIds.add(message.id)
        if (handledMsgIds.size > 200) {
          const oldest = handledMsgIds.values().next().value
          handledMsgIds.delete(oldest)
        }
        // 打断整回合重启时，新回合第一步只 claim next-turn；因此把消息统一放到 next-turn 最前
        const inbox = agent.inbox
        const moveToNextTurnFront = () => {
          if (!inbox || typeof inbox.splice !== 'function') return
          if (Array.isArray(inbox.nextStep)) {
            const si = inbox.nextStep.findIndex((m) => m && m.id === message.id)
            if (si !== -1) inbox.splice('next-step', si, 1, [])
          }
          if (Array.isArray(inbox.nextTurn)) {
            const ti = inbox.nextTurn.findIndex((m) => m && m.id === message.id)
            if (ti > 0) {
              inbox.splice('next-turn', ti, 1, [])
              inbox.splice('next-turn', 0, 0, [message])
            } else if (ti === -1) {
              inbox.splice('next-turn', 0, 0, [message])
            }
          }
        }
        if (agent.status === 'running' && typeof agent.cancel === 'function') {
          moveToNextTurnFront()
          agent.cancel({ kind: 'user' }, { keepInbox: true })
          if (typeof agent.wakeDriver === 'function') agent.wakeDriver(true)
          // 兜底：若因任何原因驱动已归 idle 且消息仍在收件箱未被领取，直接唤醒驱动领取
          const t = setTimeout(() => {
            try {
              if (agent.status === 'idle' && inbox && typeof agent.wakeDriver === 'function') {
                const stillThere = (Array.isArray(inbox.nextTurn) && inbox.nextTurn.some((m) => m && m.id === message.id)) ||
                  (Array.isArray(inbox.nextStep) && inbox.nextStep.some((m) => m && m.id === message.id))
                if (stillThere) agent.wakeDriver()
              }
            } catch (_e) {}
          }, 1000)
          if (typeof t.unref === 'function') t.unref()
        }
      } catch (_e) {
        // 任何异常都不阻塞 DSH 原有入箱与驱动流程
      }
    })
  }

  // 游戏快环驾驶模式下的用户插话旁路：不打断 DSH 回复，直接把游戏指令非阻塞送达 FastLoop。
  // 本地几何指令（如“点右下角/按E”）在 FastLoop 内 <30ms 落鼠标；语义指令立即作废旧 VLM 请求并秒级重决策。
  ctx.on('agent/inbox/inserted', ({ message }) => {
    try {
      if (!gameDrive.active || !message || !message.source || message.source.kind !== 'user') return
      const blocks = Array.isArray(message.content) ? message.content : []
      const text = blocks.filter((b) => b && b.type === 'text' && b.text).map((b) => b.text).join(' ').trim()
      if (!text || text.length > 200) return
      if (DRIVE_STOP_RE.test(text)) {
        gameDrive = { ...gameDrive, active: false }
        postFastLoop({ op: 'estop' }, 3000).then(() => postFastLoop({ op: 'stop' }, 3000)).catch(() => {})
        return
      }
      if (DRIVE_ACT_RE.test(text)) {
        postFastLoop({ op: 'submit', text }).catch(() => {})
      }
    } catch (_e) {}
  })
}
