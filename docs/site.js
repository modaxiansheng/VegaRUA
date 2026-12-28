"use strict"

const element = id => document.getElementById(id)

function node(tag, content) {
  const result = document.createElement(tag)
  if (content !== undefined) result.textContent = content
  return result
}

function renderProject({ name, title, links }) {
  document.title = [name, title].join(": ")
  const words = name.trim().split(/\s+/)
  const last = words.pop()
  const heading = element("brand-name")
  if (words.length) heading.append(words.join(" ") + " ", node("em", last))
  else if (last.endsWith("RUA")) heading.append(node("em", last.slice(0, -3)), "RUA")
  else heading.textContent = last
  element("paper-title").textContent = title

  document.querySelectorAll(".resources").forEach(nav => {
    for (const [label, href] of Object.entries(links)) {
      const anchor = node("a", label)
      anchor.href = href
      anchor.innerHTML += '<svg class="icon" aria-hidden="true"><use href="#arrow"/></svg>'
      nav.append(anchor)
    }
  })
}

function renderResults(tables) {
  if (!tables?.length) return
  const target = element("result-tables")
  for (const { title, description, columns, rows, note } of tables) {
    if (!rows.length) continue
    const section = node("section")
    const heading = node("h3", title)
    heading.id = "table-" + (target.childElementCount + 1)
    section.append(heading)
    if (description) section.append(node("p", description))
    const wrapper = node("div")
    wrapper.className = "scroll"
    wrapper.tabIndex = 0
    wrapper.setAttribute("role", "region")
    wrapper.setAttribute("aria-labelledby", heading.id)
    const table = node("table")
    table.setAttribute("aria-labelledby", heading.id)
    const labels = table.createTHead().insertRow()
    columns.forEach(column => {
      const cell = node("th", column)
      cell.scope = "col"
      labels.append(cell)
    })
    const body = table.createTBody()
    rows.forEach(values => {
      const row = body.insertRow()
      values.forEach((value, index) => {
        const cell = node(index ? "td" : "th", value)
        if (!index) cell.scope = "row"
        row.append(cell)
      })
    })
    wrapper.append(table)
    section.append(wrapper)
    if (note) {
      const noteText = node("p", note)
      noteText.className = "fine"
      section.append(noteText)
    }
    target.append(section)
  }
  if (target.childElementCount) {
    document.querySelector('[href="#results"]').hidden = false
    element("results").hidden = false
  }
}

// LIBERO-Object task 1, state 23. Agent code below is excerpted from messages.json.
// Labels and scores use the same ordering as the corresponding archived report.
const cheese = { name: "Cream cheese", y: "0.2004", color: "blue" }
const butter = { name: "Butter", y: "0.3033", color: "red" }
const runs = {
  text: {
    pick: cheese,
    solved: true,
    code: 'cand = a.grounding["candidates"][0]\nheld = robo.pick(cand)',
    explanation: "The code passes the first candidate to the gripper. The cream cheese lands in the basket and the simulator confirms the agent’s success report."
  },
  text_moved: {
    pick: butter,
    solved: false,
    code: 'a = robo.locate("the cream cheese box")\ncand = a.grounding["candidates"]\nprint(cand)\ncc = [c for c in cand if c["center_xyz"][1] > 0.25][0]\n\nheld = robo.pick(cc)',
    explanation: "The agent calls locate again and filters on the y coordinate. Only the butter exceeds 0.25 m. The agent declares success after placing it in the basket. The simulator records a failure."
  },
  show: {
    pick: cheese,
    solved: true,
    code: "cc = a.grounding['candidates'][0]\nheld = robo.pick(cc)",
    explanation: "The agent identifies the blue box as candidate 1 and passes it to the gripper. The simulator confirms success."
  },
  show_moved: {
    pick: cheese,
    solved: true,
    code: "cc = a.grounding['candidates'][1]\nheld = robo.pick(cc)",
    explanation: "The agent identifies the blue box as candidate 2. Its code selects the second entry even though the butter has the higher score. The simulator confirms success."
  }
}

const controls = element("controls")
const camera = element("camera")
const evidence = element("evidence")
const query = new URLSearchParams(location.search)

function renderRun() {
  const marked = controls.elements.report.value === "show"
  const moved = controls.elements.rec.value === "moved"
  const id = (marked ? "show" : "text") + (moved ? "_moved" : "")
  const run = runs[id]
  const objects = moved ? [butter, cheese] : [cheese, butter]
  const name = (marked ? "Marked report" : "Text report") + " · " + (moved ? "Swapped" : "Original")
  camera.src = marked ? "assets/" + id + "-marked.png" : "assets/original.png"
  camera.alt = "A gripper above groceries, with a basket on the right. " + (marked
    ? objects.map((object, index) => "The " + object.color + " " + object.name.toLowerCase() + " box is marked " + (index + 1) + ".").join(" ")
    : "The blue cream cheese box and the red butter box are near the middle of the table.")
  element("view-label").textContent = marked ? "Marked view" : "Initial view"
  element("zoom-label").textContent = marked ? "Inspect crops" : "Enlarge view"
  element("enlarge").setAttribute("aria-label", marked ? "Inspect the camera image and candidate crops" : "Enlarge the initial camera image")
  element("dialog-title").textContent = marked ? name : "Initial camera view"
  element("crop-figure").hidden = !marked
  if (marked) {
    element("crops").src = "assets/" + id + "-crops.png"
    element("crops").alt = "Candidate 1 is " + objects[0].name.toLowerCase() + ". Candidate 2 is " + objects[1].name.toLowerCase() + "."
  }

  document.querySelector(".candidates").classList.toggle("numbered", marked)
  objects.forEach((item, index) => {
    element("name-" + (index + 1)).textContent = item.name
    element("y-" + (index + 1)).textContent = item.y
  })
  element("picked").textContent = run.pick.name
  element("outcome").classList.toggle("failed", !run.solved)
  element("result-icon").setAttribute("href", run.solved ? "#tick" : "#cross")
  element("verdict").textContent = run.solved ? "Success" : "Failure"
  element("which-run").textContent = name
  element("python").textContent = run.code
  element("explanation").textContent = run.explanation
  return id
}

const requested = query.get("run")
if (Object.hasOwn(runs, requested)) {
  controls.elements.report.value = requested.split("_")[0]
  controls.elements.rec.value = requested.endsWith("_moved") ? "moved" : "original"
}
controls.addEventListener("change", () => {
  const id = renderRun()
  if (location.protocol === "file:") return
  const link = new URL(location.href)
  link.searchParams.set("run", id)
  history.replaceState(null, "", link)
})

element("enlarge").addEventListener("click", () => {
  element("magnify").setAttribute("aria-pressed", "false")
  element("full").src = camera.src
  element("full").alt = camera.alt
  evidence.showModal()
})
element("magnify").addEventListener("click", event => {
  const magnify = event.currentTarget
  const viewport = element("viewport")
  const zoom = magnify.getAttribute("aria-pressed") === "false"
  magnify.setAttribute("aria-pressed", String(zoom))
  // Both archived packages sit near the horizontal center in the lower half.
  viewport.scrollLeft = (viewport.scrollWidth - viewport.clientWidth) / 2
  viewport.scrollTop = (viewport.scrollHeight - viewport.clientHeight) * 0.75
})
evidence.addEventListener("click", event => {
  if (event.target === evidence) evidence.close()
})

renderProject(window.GRASP_PROJECT)
renderRun()
renderResults(window.GRASP_RESULTS)

// The source task counts are aggregated from repro/paired/tasks.json.
function renderTaskMap(data) {
  if (!data) return
  const grid = element("task-map")
  const card = element("inspect-task")
  const signed = n => n < 0 ? "−" + Math.abs(n) : (n ? "+" + n : "0")
  const buttons = []
  const change = ([a,b,c,d]) => (d - c) - (b - a)
  function select(button, suite, index, counts) {
    for (const key of buttons) {
      key.setAttribute("aria-pressed", String(key === button))
      key.tabIndex = key === button ? 0 : -1
    }
    const [a,b,c,d] = counts
    const label = suite + " " + index
    const title = node("h4", label + (label === "Long 4" ? " · Two mugs" : ""))
    const table = node("table")
    const head = table.createTHead().insertRow()
    for (const heading of ["Interface","Text","Show","Gain"]) {
      const th = node("th", heading)
      th.scope = "col"
      head.append(th)
    }
    const body = table.createTBody()
    for (const [mode,text,show] of [["Original",a,b],["Revised",c,d]]) {
      const tr = body.insertRow()
      const th = node("th",mode)
      th.scope = "row"
      tr.append(th, node("td",text), node("td",show), node("td",signed(show-text)))
    }
    const net = node("p","Change in gain")
    net.className = "net-result"
    net.append(node("b",signed(change(counts))))
    const phrase = (n,metric) => metric + (n>0?" adds "+n:n<0?" loses "+Math.abs(n):" has the same number of") + (Math.abs(n)===1?" success":" successes")
    const detail = node("p",phrase(d-b,"Show") + ". " + phrase(c-a,"Text") + ".")
    card.replaceChildren(title,table,net,detail)
  }
  grid.append(node("span",""))
  for (let i=0;i<10;i++) {
    const column = node("span",i)
    column.className="task-number"
    grid.append(column)
  }
  for (const [suite, tasks] of Object.entries(data)) {
    const suiteLabel = node("span",suite)
    suiteLabel.className="task-name"
    grid.append(suiteLabel)
    for (const [i,counts] of tasks.entries()) {
      const value = change(counts)
      const button = node("button",signed(value))
      button.type="button"
      button.title = suite + " " + i
      button.dataset.task = i
      button.setAttribute("aria-label",suite+" task "+i+", change "+signed(value))
      button.setAttribute("aria-controls","inspect-task")
      button.className=value>0?"larger":value<0?"smaller":"neutral"
      button.style.setProperty("--intensity",Math.min(1,Math.abs(value)/24)**.68)
      if (Math.abs(value)>=13) button.classList.add("dark")
      button.addEventListener("click",()=>select(button,suite,i,counts))
      const at = buttons.length
      button.addEventListener("keydown", event => {
        const stride = window.matchMedia("(max-width: 420px)").matches ? 5 : 10
        const offsets = {ArrowLeft:-1,ArrowRight:1,ArrowUp:-stride,ArrowDown:stride}
        const off = offsets[event.key]
        if (!off) return
        event.preventDefault()
        const next = buttons[at+off]
        if (next) {
          next.click()
          next.focus()
        }
      })
      buttons.push(button)
      grid.append(button)
    }
  }
  buttons[34].click()
}
renderTaskMap(window.TASK_COUNTS)
