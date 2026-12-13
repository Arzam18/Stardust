const canvas = document.querySelector('canvas')
// SDL moves pixels between its framebuffer and the canvas on every draw.
const context = canvas.getContext('2d', { alpha: false, willReadFrequently: true })
const engine = 'https://emularity-engine.ux-b.archive.org/'
const bios = 'https://emularity-bios.ux-b.archive.org/'
const disks = 'https://cors.archive.org/cors/'
const systemDisk = disks + 'mac_MacOS_6.0.8/MacOS_6.0.8_System_Startup.img'
const gameDisk = disks + 'BattleChessMacintosh/BattleChess.img'
// Counts an event in GoatCounter (loaded in index.html). Does nothing if it is blocked.
const track = name => { try { window.goatcounter?.count({ path: name, title: name, event: true }) } catch {} }
const poster = document.querySelector('#poster')
const loader = document.querySelector('#loader')
const status = document.querySelector('#boot-status')
const progress = document.querySelector('#boot-progress')
const screen = document.querySelector('#screen')
const archiveError = document.querySelector('#boot-error')
const cacheHint = 'battle-chess-booted'
const stages = [
  'Preparing the emulator…',
  'Loading the game disks…',
  'Booting the Macintosh…',
  'Opening the Battle Chess disk…',
  'Starting Battle Chess…',
  'Setting up the board…',
  'Ready to play',
]
let stage = 0

function advance(next) {
  if (next <= stage) return
  stage = next
  status.textContent = stages[stage]
  progress.setAttribute('aria-valuenow', stage)
  progress.style.setProperty('--loaded', stage / (stages.length - 1))
}

// Emularity stores mounted files in IndexedDB. Only warm the disk requests
// on the first visit. If that cache was cleared, Emularity fetches them again.
function preloadDisks() {
  try {
    if (localStorage.getItem(cacheHint)) return
  } catch {}
  for (const url of [systemDisk, gameDisk]) {
    const link = document.createElement('link')
    link.rel = 'preload'
    link.as = 'fetch'
    link.crossOrigin = 'anonymous'
    link.href = url
    document.head.append(link)
  }
}

function loadScript(url) {
  return new Promise((resolve, reject) => {
    const script = document.createElement('script')
    script.src = url
    script.onload = resolve
    script.onerror = reject
    document.head.append(script)
  })
}

const downloadTimeout = setTimeout(failed, 60000)
const monitor = new MutationObserver(() => {
  if (screen.querySelector('.emularity-download-failure')) failed()
})

function failed() {
  track('bc-failed')
  clearTimeout(downloadTimeout)
  monitor.disconnect()
  loader.hidden = true
  archiveError.hidden = false
}

function boot() {
  const P = window.PCELoader
  const mount = (name, url) => P.mountFile('/' + name, P.fetchFile(name, url))
  const config = P(
    P.model('macplus'), P.nativeResolution(512, 342), P.scale(1),
    P.emulatorJS(engine + 'pce-macplus.js.gz'),
    P.locateAdditionalEmulatorJS(file => engine + file),
    P.fileSystemKey('BattleChessMacintosh'),
    ...['pce-macplus.rom', 'pce-macplus-pcex.rom', 'pce-macplus-pram.dat'].map(file => mount(file, bios + file)),
    mount('pce-macplus.cfg', 'https://emularity-config.ux-b.archive.org/pce-macplus.cfg'),
    mount('fd1.img', systemDisk),
    mount('fd2.img', gameDisk),
  )
  monitor.observe(screen, { subtree: true, attributes: true, attributeFilter: ['class'] })
  advance(1)
  new window.Emulator(canvas, async () => {
    clearTimeout(downloadTimeout)
    monitor.disconnect()
    archiveError.hidden = true
    loader.hidden = false
    advance(2)
    try {
      if (!await launch()) throw new Error('The board did not appear')
      advance(6)
      track('bc-ready')
      try { localStorage.setItem(cacheHint, '1') } catch {}
    } catch (error) {
      console.warn('Automatic launch ended:', error)
      failed()
    }
    // If the game layout changes, let visitors finish opening it in Finder.
    poster.hidden = true
    screen.setAttribute('aria-busy', 'false')
    setTimeout(() => { loader.hidden = true }, stage === 6 ? 500 : 0)
    canvas.tabIndex = 0
    if (document.activeElement === document.body) canvas.focus({ preventScroll: true })
  }, config)
    .setSplashImage('data:image/gif;base64,R0lGODlhAQABAAD/ACwAAAAAAQABAAACADs=')
    .start({ hasCustomCSS: true })
}

preloadDisks()
Promise.all([
  loadScript('https://archive.org/services/emularity/engine/browserfs.min.js'),
  loadScript('https://emularity-config.ux-b.archive.org/loader.js'),
]).then(boot).catch(failed)

// Unlock the Mac's sound after a real interaction on autoplay-restricted browsers.
function unlockAudio() {
  const audio = window.SDL?.audioContext
  if (audio?.state === 'suspended') audio.resume().catch(() => {})
}
window.addEventListener('pointerdown', unlockAudio)
window.addEventListener('keydown', unlockAudio)

const wait = ms => new Promise(resolve => setTimeout(resolve, ms))

function mouse(type, clientX, clientY, buttons = 0) {
  canvas.dispatchEvent(new MouseEvent(type, {
    clientX, clientY, buttons, bubbles: true, cancelable: true, view: window,
  }))
}

// The Mac polls the mouse. Separate movement, press and release so even a
// tap shorter than one emulator frame is seen at the intended square.
async function settle(ms, frames) {
  const loop = window.Browser?.mainLoop
  const target = loop?.currentFrameNumber + frames
  await wait(ms)
  for (let i = 0; i < 12 && loop?.currentFrameNumber < target; i++) await wait(16)
}

let finger
let input = Promise.resolve()
async function tap(point) {
  mouse('mousemove', point.startX, point.startY)
  await settle(100, 4)
  if (point.cancelled) return
  mouse('mousedown', point.startX, point.startY, 1)
  point.pressed = true
  if (point.x !== point.startX || point.y !== point.startY) {
    await settle(18, 1)
    mouse('mousemove', point.x, point.y, 1)
  }
  await Promise.all([point.released, settle(120, 5)])
  mouse('mouseup', point.x, point.y)
  await settle(18, 1)
}

function release(cancelled) {
  if (!finger) return
  finger.cancelled = cancelled
  finger.finish()
  finger = null
}

function touch(event) {
  event.preventDefault()
  event.stopImmediatePropagation()
  if (event.type === 'touchstart') {
    if (finger) return
    const { identifier, clientX, clientY } = event.changedTouches[0]
    const point = { identifier, startX: clientX, startY: clientY, x: clientX, y: clientY }
    point.released = new Promise(resolve => { point.finish = resolve })
    finger = point
    input = input.then(() => tap(point))
    return
  }
  const current = Array.from(event.changedTouches).find(t => t.identifier === finger?.identifier)
  if (!current) return
  if (event.type === 'touchmove') {
    finger.x = current.clientX
    finger.y = current.clientY
    if (finger.pressed) mouse('mousemove', finger.x, finger.y, 1)
  } else {
    release(event.type === 'touchcancel')
  }
}

for (const type of ['touchstart', 'touchmove', 'touchend', 'touchcancel']) {
  canvas.addEventListener(type, touch, { capture: true, passive: false })
}
window.addEventListener('blur', () => release(true))

async function click(x, y, count = 2) {
  function send(type, buttons = 0) {
    const rect = canvas.getBoundingClientRect()
    mouse(type, rect.left + x * rect.width / 512, rect.top + y * rect.height / 342, buttons)
  }
  send('mousemove')
  await settle(180, 6)
  for (let i = 0; i < count; i++) {
    send('mousedown', 1)
    await settle(75, 3)
    send('mouseup')
    await settle(75, 3)
  }
}

// Finder and the game draw directly to a monochrome framebuffer. Sample small
// regions only during startup so slower machines never have to race a timer.
function whiteFraction(x, y, width, height) {
  const pixels = context.getImageData(x, y, width, height).data
  let white = 0
  for (let i = 0; i < pixels.length; i += 4) if (pixels[i] > 128) white++
  return white / (width * height)
}

// In-app browsers can cap animation callbacks at 30 Hz. When that happens
// run the Mac on a separate 60 Hz timer, keeping normal frame sync elsewhere.
function syncPlayback(timing, interval) {
  let sample
  function measure() {
    cancelAnimationFrame(sample)
    timing(1, interval)
    if (document.hidden) return
    let start, frames = 0
    function count(time) {
      start ??= time
      if (frames++ < 15) sample = requestAnimationFrame(count)
      else if (time - start > 340) timing(0, 16)
    }
    sample = requestAnimationFrame(count)
  }
  document.addEventListener('visibilitychange', measure)
  measure()
}

async function waitForScreen(ms) {
  await wait(ms)
  while (document.hidden) {
    await new Promise(resolve => document.addEventListener('visibilitychange', resolve, { once: true }))
  }
}

async function launch() {
  const loop = window.Browser?.mainLoop
  const timing = window._emscripten_set_main_loop_timing
  const boost = typeof timing === 'function' && loop?.timingMode === 1
  const originalInterval = loop?.timingValue
  // Shorten the startup frame interval and restore frame sync for play.
  if (boost) timing(0, 1)
  try {
    for (let poll = 0; poll < 320; poll++) {
      await waitForScreen(100)
      const menu = whiteFraction(215, 2, 110, 15)
      // Swap the cover for the first visible frame without resizing the canvas.
      if (!poster.hidden && menu > .1) poster.hidden = true
      if (menu > .76 && menu < .88) {
        // The game has replaced Finder's menu bar. Dismiss the title once drawn.
        const title = whiteFraction(10, 24, 490, 90)
        if (title > .14 && title < .30) {
          advance(5)
          await click(255, 195, 1)
          // Keep the startup cadence while the first board and pieces are drawn.
          // Slow phones may need longer than 12 seconds to draw both ranks.
          const startFrame = loop?.currentFrameNumber
          for (let poll = 0; poll < 180; poll++) {
            await waitForScreen(200)
            if (poll >= 60 && loop?.currentFrameNumber - startFrame > 1400) break
            // The board header becomes bright before the two ranks fill in.
            const boardHeader = whiteFraction(8, 22, 490, 26)
            if (boardHeader > .55 &&
                whiteFraction(55, 75, 400, 25) < .48 &&
                whiteFraction(35, 220, 445, 32) < .576 &&
                whiteFraction(12, 272, 485, 66) > .591) return true
          }
          return false
        }
      } else if (menu > .98) {
        const files = whiteFraction(28, 70, 230, 75)
        const disk = whiteFraction(443, 124, 55, 12)
        // The startup window can resemble the file list before the disk appears.
        if (stage >= 3 && files > .8 && files < .96) {
          advance(4)
          await click(23, 105)
          await wait(700)
        } else if ((disk > .72 && disk < .99) || (disk > .01 && disk < .28)) {
          advance(3)
          await click(471, 104)
          await wait(400)
        }
      }
    }
    throw new Error('The Battle Chess title screen did not appear')
  } finally {
    if (boost) syncPlayback(timing, originalInterval)
  }
}
