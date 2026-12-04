(() => {
  const STORAGE_KEY = "concept-library-sidebar"
  const DESKTOP_MQ = "(min-width: 1200px)"
  const TRANSITION_MS = 300

  let transitionTimer = null

  function isCollapsed() {
    return document.documentElement.getAttribute("data-sidebar") === "collapsed"
  }

  function persistState(collapsed) {
    try {
      localStorage.setItem(STORAGE_KEY, collapsed ? "collapsed" : "expanded")
    } catch (_err) {
      // Ignore storage failures in restricted browsing contexts.
    }
  }

  function isEditableTarget(target) {
    if (!target || !(target instanceof Element)) return false
    if (
      target.closest(
        'input, textarea, select, [contenteditable=""], [contenteditable="true"], [contenteditable="plaintext-only"]',
      )
    ) {
      return true
    }
    return target.isContentEditable === true
  }

  function syncButton(btn, collapsed) {
    const label = collapsed ? "Expand sidebar" : "Collapse sidebar"
    btn.setAttribute("aria-expanded", collapsed ? "false" : "true")
    btn.setAttribute("aria-label", label)
    btn.setAttribute("data-tooltip", label)
    btn.dataset.state = collapsed ? "collapsed" : "expanded"
  }

  function syncAllButtons(collapsed) {
    document.querySelectorAll(".sidebar-collapse-toggle").forEach((btn) => {
      syncButton(btn, collapsed)
    })
  }

  function applyState(collapsed, { animate = false, persist = true } = {}) {
    const root = document.documentElement
    if (animate) {
      root.classList.add("sidebar-transitioning")
      if (transitionTimer !== null) {
        window.clearTimeout(transitionTimer)
      }
      transitionTimer = window.setTimeout(() => {
        root.classList.remove("sidebar-transitioning")
        transitionTimer = null
      }, TRANSITION_MS)
    }

    if (collapsed) {
      root.setAttribute("data-sidebar", "collapsed")
    } else {
      root.removeAttribute("data-sidebar")
    }

    if (persist) {
      persistState(collapsed)
    }
    syncAllButtons(collapsed)
  }

  function createToggleButton() {
    const btn = document.createElement("button")
    btn.type = "button"
    btn.className = "sidebar-collapse-toggle"
    btn.setAttribute("aria-controls", "quartz-left-sidebar")
    btn.innerHTML =
      '<svg xmlns="http://www.w3.org/2000/svg" width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polyline points="15 18 9 12 15 6"></polyline></svg>'

    btn.addEventListener("click", () => {
      if (!window.matchMedia(DESKTOP_MQ).matches) return
      applyState(!isCollapsed(), { animate: true, persist: true })
    })

    return btn
  }

  function mountToggle() {
    const page = document.querySelector('#quartz-root[data-frame="default"]')
    const sidebar = page?.querySelector("#quartz-body > .sidebar.left")
    if (!sidebar) return

    if (!sidebar.id) {
      sidebar.id = "quartz-left-sidebar"
    }

    let btn = sidebar.querySelector(":scope > .sidebar-collapse-toggle")
    if (!btn) {
      btn = createToggleButton()
      sidebar.appendChild(btn)
    }

    syncButton(btn, isCollapsed())
  }

  function bindGlobalListeners() {
    if (window.__conceptLibrarySidebarBound) return
    window.__conceptLibrarySidebarBound = true

    document.addEventListener("keydown", (event) => {
      if (event.key !== "[" || event.metaKey || event.ctrlKey || event.altKey) return
      if (!window.matchMedia(DESKTOP_MQ).matches) return
      if (isEditableTarget(event.target) || isEditableTarget(document.activeElement)) return
      if (!document.querySelector('#quartz-root[data-frame="default"] #quartz-body > .sidebar.left')) {
        return
      }
      event.preventDefault()
      applyState(!isCollapsed(), { animate: true, persist: true })
    })

    window.addEventListener("storage", (event) => {
      if (event.key !== STORAGE_KEY) return
      applyState(event.newValue === "collapsed", { animate: false, persist: false })
    })

    document.addEventListener("nav", mountToggle)
  }

  bindGlobalListeners()
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", mountToggle, { once: true })
  } else {
    mountToggle()
  }
})()
