/**
 * lively-timeline — client half.
 *
 * 两件事：
 *  1. 右侧栏「时间轴」页：轮询 /api/lively/events，展示 Lively 共享时间轴
 *     （用户指令、回复、思考、执行动作、屏幕变化），与分支忙碌状态。
 *  2. 输入框语聊按钮：conversation.input.right 席位，点击切换 Lively 一直通话
 *     （/api/lively/voicechat）。通话中麦克风常开、VAD 断句、识别文本直接进
 *     Lively 时间轴并触发执行，回复由 Lively TTS 播报——DSH 这边只负责开关。
 *
 * 没有构建步骤：直接手写 __ModuleLoader__ 惰性工厂，React 由页面模块表提供。
 */
window.__ModuleLoader__.load({
  id: 'lively-timeline',
  factory(require) {
    const React = require('react')
    const h = React.createElement
    const { useState, useEffect, useRef, useCallback } = React

    const CSS = `
.lively-tl{
  display:flex; flex-direction:column; gap:10px; min-height:0; flex:1;
  padding:10px; overflow-y:auto; scrollbar-width:thin;
  font-family:-apple-system,"Segoe UI","Microsoft YaHei",system-ui,sans-serif;
  font-size:12.5px;
}
.lively-tl .bar{display:flex; align-items:center; gap:8px; flex:none;}
.lively-tl .bar .dot{width:9px;height:9px;border-radius:50%;flex:none;}
.lively-tl .bar .dot.on{background:#3fb950; box-shadow:0 0 6px #3fb95088;}
.lively-tl .bar .dot.off{background:#6e7681;}
.lively-tl .bar .t{font-weight:600; font-size:13px;}
.lively-tl .bar .muted{color:#8b949e; font-size:11px; margin-left:auto;}
.lively-tl .branch{display:flex; gap:6px; flex:none; flex-wrap:wrap;}
.lively-tl .branch .b{
  font:600 10.5px ui-monospace,Consolas,monospace; padding:2px 7px; border-radius:6px;
  border:1px solid #30363d; color:#8b949e; background:#161b22;
}
.lively-tl .branch .b.busy{color:#d29922; border-color:#d2992266;}
.lively-tl .list{display:flex; flex-direction:column; gap:6px;}
.lively-tl .ev{
  border:1px solid #30363d; border-radius:8px; padding:6px 8px; background:#0d1117;
  display:flex; flex-direction:column; gap:3px;
}
.lively-tl .ev .head{display:flex; align-items:center; gap:6px;}
.lively-tl .ev .kind{
  font:700 10px ui-monospace,Consolas,monospace; letter-spacing:.04em;
  padding:1px 6px; border-radius:5px; text-transform:uppercase;
}
.lively-tl .ev .kind.user_speech{background:#1f6feb33; color:#58a6ff; border:1px solid #1f6feb66;}
.lively-tl .ev .kind.reply{background:#23863633; color:#3fb950; border:1px solid #23863666;}
.lively-tl .ev .kind.thought{background:#8957e533; color:#bc8cff; border:1px solid #8957e566;}
.lively-tl .ev .kind.action{background:#9e6a0333; color:#d29922; border:1px solid #9e6a0366;}
.lively-tl .ev .kind.action_result{background:#1f6feb22; color:#79c0ff; border:1px solid #1f6feb44;}
.lively-tl .ev .kind.screen{background:#21262d; color:#6e7681; border:1px solid #30363d;}
.lively-tl .ev .kind.note{background:#21262d; color:#8b949e; border:1px solid #30363d;}
.lively-tl .ev .src{font-size:10px; color:#6e7681;}
.lively-tl .ev .body{color:#c9d1d9; line-height:1.5; word-break:break-word;}
.lively-tl .ev .body.dim{color:#8b949e;}
.lively-tl .empty{color:#6e7681; padding:16px 4px; text-align:center;}
.lively-voice{display:inline-flex; align-items:center;}
.lively-voice button{
  display:inline-flex; align-items:center; justify-content:center;
  width:28px; height:28px; border-radius:8px; border:1px solid #30363d;
  background:#161b22; color:#8b949e; cursor:pointer; padding:0;
}
.lively-voice button:hover{border-color:#58a6ff; color:#58a6ff;}
.lively-voice button.on{
  background:#da3633; border-color:#da3633; color:#fff;
  animation:lively-pulse 1.4s ease-in-out infinite;
}
@keyframes lively-pulse{0%,100%{box-shadow:0 0 0 0 #da363366;}50%{box-shadow:0 0 0 5px #da363300;}}
.lively-voice button svg{display:block;}
.lively-bcast{display:inline-flex; align-items:center; margin-left:4px;}
.lively-bcast button{
  display:inline-flex; align-items:center; justify-content:center;
  width:28px; height:28px; border-radius:8px; border:1px solid #30363d;
  background:#161b22; color:#8b949e; cursor:pointer; padding:0;
}
.lively-bcast button:hover{border-color:#3fb950; color:#3fb950;}
.lively-bcast button.off{color:#6e7681; border-color:#30363d;}
.lively-bcast button.off:hover{border-color:#da3633; color:#da3633;}
.lively-bcast button svg{display:block;}
`

    const jfetch = (p, opt) =>
      fetch('/api/lively' + p, Object.assign({ credentials: 'same-origin' }, opt))
        .then((r) => r.json())

    // -----------------------------------------------------------------------
    // 时间轴页
    // -----------------------------------------------------------------------
    const KIND_LABEL = {
      user_speech: '指令', reply: '回复', thought: '思考', action: '执行',
      action_result: '回执', screen: '屏幕', note: '备注', summary: '摘要', audio: '语音',
    }

    function evBody(e) {
      const d = e.data || {}
      if (e.kind === 'user_speech') return d.text || ''
      if (e.kind === 'reply') return d.text || ''
      if (e.kind === 'thought') return d.text || d.advice || ''
      if (e.kind === 'action') return (d.do || '') + ' ' + JSON.stringify(d.args || {}) + (d.why ? ' — ' + d.why : '')
      if (e.kind === 'action_result') return (d.ok ? '成功' : '失败') + (d.why ? '：' + d.why : '')
      if (e.kind === 'screen') return 'diff=' + (d.diff != null ? d.diff : '?') + (d.desc ? ' ' + d.desc : '')
      if (e.kind === 'note') return d.why || d.text || ''
      if (e.kind === 'summary') return d.text || ''
      return JSON.stringify(d).slice(0, 160)
    }

    function TimelinePanel() {
      const [snap, setSnap] = useState(null)
      const [err, setErr] = useState(null)
      const boxRef = useRef(null)
      const stickRef = useRef(true)

      const pull = useCallback(() => {
        jfetch('/events').then((d) => {
          if (d && d.events) { setSnap(d); setErr(null) }
          else setErr(d && d.error ? d.error : 'no data')
        }).catch((e) => setErr(String(e.message || e)))
      }, [])

      useEffect(() => {
        pull()
        const t = setInterval(pull, 1500)
        return () => clearInterval(t)
      }, [pull])

      // 滚动跟随：用户往上翻时停止自动滚，回到底部时恢复
      const onScroll = () => {
        const el = boxRef.current
        if (!el) return
        stickRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 60
      }
      useEffect(() => {
        const el = boxRef.current
        if (el && stickRef.current) el.scrollTop = el.scrollHeight
      }, [snap])

      if (err) return h('div', { className: 'lively-tl' },
        h('div', { className: 'bar' }, h('span', { className: 'dot off' }),
          h('span', { className: 't' }, 'Lively 时间轴'),
          h('span', { className: 'muted' }, '离线')),
        h('div', { className: 'empty' }, 'Lively 未运行或不可达：' + err))

      if (!snap) return h('div', { className: 'lively-tl' }, h('div', { className: 'empty' }, '加载中…'))

      const st = snap.status || {}
      const vc = st.voicechat || {}
      const branches = st.branches || {}
      const events = (snap.events || []).slice(-120)

      return h('div', { className: 'lively-tl' },
        h('div', { className: 'bar' },
          h('span', { className: 'dot ' + (vc.active ? 'on' : 'off') }),
          h('span', { className: 't' }, 'Lively 时间轴'),
          h('span', { className: 'muted' },
            '帧率 ' + (st.perception ? Math.round(st.perception.fps || 0) : '–') + ' fps · ' +
            (vc.active ? '语聊中' : '语聊关') + (vc.muted ? ' · 播报静音' : ''))),
        h('div', { className: 'branch' },
          Object.entries(branches).map(([name, b]) =>
            h('span', { key: name, className: 'b' + (b.busy ? ' busy' : '') },
              name + (b.busy ? ' · 忙' : '')))),
        h('div', { className: 'list', ref: boxRef, onScroll },
          events.length === 0
            ? h('div', { className: 'empty' }, '暂无事件')
            : events.map((e, i) => h('div', { className: 'ev', key: i },
              h('div', { className: 'head' },
                h('span', { className: 'kind ' + e.kind }, KIND_LABEL[e.kind] || e.kind),
                e.kind === 'user_speech'
                  ? h('span', { className: 'src' }, (e.data || {}).source === 'voice' ? '语音' : '文字')
                  : null),
              h('div', { className: 'body' + (e.kind === 'screen' ? ' dim' : '') }, evBody(e))))),
      )
    }

    const TimelineTitle = () => '时间轴'

    // -----------------------------------------------------------------------
    // 语聊按钮（输入框工具行）
    // -----------------------------------------------------------------------
    const MIC_SVG = h('svg', { viewBox: '0 0 16 16', width: 15, height: 15, 'aria-hidden': true },
      h('path', { fill: 'currentColor',
        d: 'M8 1.5a2.5 2.5 0 0 0-2.5 2.5v4a2.5 2.5 0 0 0 5 0V4A2.5 2.5 0 0 0 8 1.5Z' }),
      h('path', { fill: 'currentColor',
        d: 'M3.5 7.5a.75.75 0 0 1 .75.75 3.75 3.75 0 0 0 7.5 0 .75.75 0 0 1 1.5 0 5.25 5.25 0 0 1-4.5 5.2v1.05h1.75a.75.75 0 0 1 0 1.5h-5a.75.75 0 0 1 0-1.5H6.75V13.45A5.25 5.25 0 0 1 2.75 8.25a.75.75 0 0 1 .75-.75Z' }))

    function VoiceButton() {
      const [vc, setVc] = useState(null)
      const [busy, setBusy] = useState(false)

      const pull = useCallback(() => {
        jfetch('/events').then((d) => {
          if (d && d.status && d.status.voicechat) setVc(d.status.voicechat)
        }).catch(() => {})
      }, [])

      useEffect(() => {
        pull()
        const t = setInterval(pull, 2000)
        return () => clearInterval(t)
      }, [pull])

      const active = !!(vc && vc.active)
      const click = () => {
        if (busy) return
        setBusy(true)
        jfetch('/voicechat', { method: 'POST' }).then((d) => {
          if (d && d.status) setVc(d)
        }).catch(() => {}).finally(() => setBusy(false))
      }

      return h('span', { className: 'lively-voice' },
        h('button', {
          type: 'button',
          className: active ? 'on' : '',
          disabled: busy,
          title: active ? '结束语聊（麦克风常开中，点击停止）' : '开始语聊（一直通话，说话即执行）',
          'aria-label': active ? '结束语聊' : '开始语聊',
          onClick: click,
        }, MIC_SVG))
    }

    // -----------------------------------------------------------------------
    // 播报开关按钮（输入框工具行，语聊按钮右侧）：开 = 回复语音播报，关 = 只出文字省 TTS 延迟
    // -----------------------------------------------------------------------
    const SPEAKER_SVG = h('svg', { viewBox: '0 0 16 16', width: 15, height: 15, 'aria-hidden': true },
      h('path', { fill: 'currentColor',
        d: 'M8 2.5 4.8 5.2H2.5a.5.5 0 0 0-.5.5v4.6a.5.5 0 0 0 .5.5h2.3L8 13.5Z' }),
      h('path', { fill: 'none', stroke: 'currentColor', 'stroke-width': '1.3', 'stroke-linecap': 'round',
        d: 'M10.5 5.5a3.5 3.5 0 0 1 0 5M12.3 3.8a6 6 0 0 1 0 8.4' }))
    const SPEAKER_OFF_SVG = h('svg', { viewBox: '0 0 16 16', width: 15, height: 15, 'aria-hidden': true },
      h('path', { fill: 'currentColor',
        d: 'M8 2.5 4.8 5.2H2.5a.5.5 0 0 0-.5.5v4.6a.5.5 0 0 0 .5.5h2.3L8 13.5Z' }),
      h('path', { fill: 'none', stroke: 'currentColor', 'stroke-width': '1.4', 'stroke-linecap': 'round',
        d: 'M10.5 6l4 4M14.5 6l-4 4' }))

    function BroadcastButton() {
      const [on, setOn] = useState(true)
      const [busy, setBusy] = useState(false)

      const pull = useCallback(() => {
        jfetch('/events').then((d) => {
          const vc = d && d.status && d.status.voicechat
          if (vc && vc.broadcast != null) setOn(!!vc.broadcast)
        }).catch(() => {})
      }, [])

      useEffect(() => {
        pull()
        const t = setInterval(pull, 2000)
        return () => clearInterval(t)
      }, [pull])

      const click = () => {
        if (busy) return
        setBusy(true)
        jfetch('/broadcast', { method: 'POST' }).then((d) => {
          if (d && d.broadcast != null) setOn(!!d.broadcast)
        }).catch(() => {}).finally(() => setBusy(false))
      }

      return h('span', { className: 'lively-bcast' },
        h('button', {
          type: 'button',
          className: on ? '' : 'off',
          disabled: busy,
          title: on ? '播报开：回复会语音朗读（点击关闭，省掉语音合成延迟）' : '播报关：回复只出文字（点击开启语音播报）',
          'aria-label': on ? '关闭播报' : '开启播报',
          onClick: click,
        }, on ? SPEAKER_SVG : SPEAKER_OFF_SVG))
    }

    // -----------------------------------------------------------------------
    // 注册
    // -----------------------------------------------------------------------
    const TL = { id: 'lively-timeline-page', kind: 'lively-timeline.page' }

    return {
      inject: ['slots', 'sidebarRightTabs', 'sidebarRight'],
      apply(ctx) {
        ctx.effect(() => {
          const el = document.createElement('style')
          el.setAttribute('data-lively-timeline', '')
          el.textContent = CSS
          document.head.appendChild(el)
          return () => el.remove()
        }, 'lively-timeline: styles')

        // 右侧栏「时间轴」页：引导页留一个入口盒子
        ctx.effect(() => ctx.sidebarRightTabs.register({
          id: TL.id,
          kind: TL.kind,
          priority: 'extension',
          title: () => '时间轴',
          guide: [{ id: TL.id, order: 39, title: () => '时间轴', description: () => 'Lively 共享时间轴与分支状态' }],
        }), 'lively-timeline: page type')

        ctx.slots.inject('sidebar.right.pane.tab', () => ctx.slots.register(
          { name: 'sidebar.right.pane.tab', key: TL.id }, TimelinePanel))
        ctx.slots.inject('sidebar.right.pane.tab.title', () => ctx.slots.register(
          { name: 'sidebar.right.pane.tab.title', key: TL.id }, TimelineTitle))

        // 输入框工具行（提交按钮左侧）：语聊开关 + 播报开关
        ctx.slots.inject('conversation.input.right', () => ctx.slots.register(
          { name: 'conversation.input.right', id: 'lively-voice', order: 10, label: '语聊' },
          VoiceButton))
        ctx.slots.inject('conversation.input.right', () => ctx.slots.register(
          { name: 'conversation.input.right', id: 'lively-bcast', order: 11, label: '播报' },
          BroadcastButton))

        // 会话就绪后自动把时间轴页摆到右栏，和 clow-console 的六页并排
        ctx.effect(() => {
          let opened = false
          const tryOpen = () => {
            if (opened) return
            opened = true
            try { ctx.sidebarRight.openTab(TL.kind) } catch {}
          }
          const timers = [setTimeout(tryOpen, 2500), setTimeout(tryOpen, 6000)]
          return () => timers.forEach(clearTimeout)
        }, 'lively-timeline: auto-open tab')
      },
    }
  },
})
