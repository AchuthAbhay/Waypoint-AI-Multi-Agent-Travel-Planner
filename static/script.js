// The thread id only lives for one dispatch (draft -> review -> final).
// Each new request starts a fresh thread on the server.
let currentThreadId = null;
let latestAnswerMarkdown = "";
let waitingForApproval = false;
let waitingForClarification = false;
let isBusy = false;
localStorage.removeItem("travel_thread_id");

const AGENT_LABELS = {
  flight_agent: "Flight Agent",
  hotel_agent: "Hotel Agent",
  weather_agent: "Weather Agent",
  facts_agent: "Visa & Currency Agent",
  budget_agent: "Budget Agent",
  itinerary_agent: "Itinerary Agent"
};

// Progress text for each step: [while running, when done].
const STEP_TEXT = {
  supervisor: ["Understanding your request", "Request understood"],
  revision_planner: ["Planning the revision", "Revision planned"],
  flight_agent: ["Searching flights", "Flights researched"],
  hotel_agent: ["Finding hotels", "Hotels found"],
  weather_agent: ["Checking the weather", "Weather checked"],
  facts_agent: ["Checking visa rules and exchange rates", "Visa and currency checked"],
  budget_agent: ["Estimating the budget", "Budget estimated"],
  itinerary_agent: ["Writing the draft itinerary", "Draft itinerary written"],
  final_agent: ["Polishing the final plan", "Final plan ready"]
};

const progress = {
  steps: new Map(),
  startedAt: 0,
  timer: null
};

function formatSeconds(ms) {
  const seconds = ms / 1000;
  return seconds < 10 ? `${seconds.toFixed(1)}s` : `${Math.round(seconds)}s`;
}

function startProgress(title) {
  const section = document.getElementById("progressSection");
  document.getElementById("progressList").innerHTML = "";
  document.getElementById("progressTitle").textContent = title;
  progress.steps.clear();
  progress.startedAt = Date.now();

  const timerBadge = document.getElementById("progressTimer");
  timerBadge.textContent = "0s";
  clearInterval(progress.timer);
  progress.timer = setInterval(() => {
    timerBadge.textContent = formatSeconds(Date.now() - progress.startedAt);
  }, 500);

  section.classList.remove("hidden");
  section.scrollIntoView({ behavior: "smooth", block: "start" });
}

function finishProgress(title) {
  clearInterval(progress.timer);
  progress.timer = null;
  document.getElementById("progressTitle").textContent = title;
  document.getElementById("progressTimer").textContent =
    `Done in ${formatSeconds(Date.now() - progress.startedAt)}`;
}

function progressStep(node) {
  if (progress.steps.has(node)) {
    return progress.steps.get(node);
  }
  const item = document.createElement("li");
  item.className = "progress-step waiting";
  item.innerHTML = '<span class="step-icon" aria-hidden="true"></span>' +
    '<span class="step-text"></span><span class="step-time">waiting</span>';
  item.querySelector(".step-text").textContent = (STEP_TEXT[node] || [node])[0];
  document.getElementById("progressList").appendChild(item);

  const step = { item, startedAt: 0 };
  progress.steps.set(node, step);
  return step;
}

function updateProgress(event) {
  const step = progressStep(event.node);
  const [runningText, doneText] = STEP_TEXT[event.node] || [event.node, event.node];
  const text = step.item.querySelector(".step-text");
  const time = step.item.querySelector(".step-time");
  step.item.className = `progress-step ${event.status}`;

  if (event.status === "running") {
    step.startedAt = Date.now();
    text.textContent = `${runningText}...`;
    time.textContent = "working";
  } else {
    text.textContent = event.status === "done" ? doneText : `${runningText} failed`;
    time.textContent = step.startedAt ? formatSeconds(Date.now() - step.startedAt) : "";
  }

  // Once the plan is known, list the steps still to come.
  (event.agents || []).forEach((agent) => progressStep(agent));
}

// POST to a streaming endpoint and handle its Server-Sent Events.
// Resolves with the final result (same fields as the JSON endpoints).
async function streamWorkflow(url, payload, title) {
  startProgress(title);

  const response = await fetch(url, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "Accept": "text/event-stream"
    },
    body: JSON.stringify(payload)
  });

  const contentType = response.headers.get("Content-Type") || "";
  if (!response.ok || !contentType.includes("text/event-stream")) {
    // Validation errors (400/409) come back as plain JSON before any stream.
    let message = `Request failed (${response.status}).`;
    try {
      const data = await response.json();
      message = data.error || message;
    } catch (parseError) {
      // Not JSON: keep the generic message.
    }
    throw new Error(message);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let result = null;

  while (true) {
    const { value, done } = await reader.read();
    if (done) {
      break;
    }
    buffer += decoder.decode(value, { stream: true });

    let boundary;
    while ((boundary = buffer.indexOf("\n\n")) !== -1) {
      const block = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);

      // Lines starting with ":" are keep-alive comments.
      const data = block
        .split("\n")
        .filter((line) => line.startsWith("data:"))
        .map((line) => line.slice(5).trimStart())
        .join("\n");
      if (!data) {
        continue;
      }

      const event = JSON.parse(data);
      if (event.type === "started") {
        currentThreadId = event.thread_id;
      } else if (event.type === "progress") {
        updateProgress(event);
      } else if (event.type === "error") {
        finishProgress("Something went wrong");
        throw new Error(event.error || "The travel workflow failed.");
      } else if (event.type === "result") {
        result = { success: true, ...event };
      }
    }
  }

  if (!result) {
    finishProgress("Connection lost");
    throw new Error("The connection closed before the plan was finished. Please try again.");
  }

  finishProgress(
    result.requires_clarification ? "A question for you" :
    result.requires_approval ? "Draft ready for review" :
    result.guardrail_allowed === false ? "Request not supported" :
    "Final plan ready"
  );
  return result;
}

function setPrompt(text) {
  document.getElementById("userInput").value = text;
}

function setLoading(isLoading, mode = "draft") {
  const sendBtn = document.getElementById("sendBtn");
  const btnText = document.getElementById("btnText");
  const btnLoader = document.getElementById("btnLoader");
  const approveBtn = document.getElementById("approveBtn");
  const reviseBtn = document.getElementById("reviseBtn");

  isBusy = isLoading;
  sendBtn.disabled = isLoading;
  approveBtn.disabled = isLoading;
  reviseBtn.disabled = isLoading;
  document.getElementById("clarifyBtn").disabled = isLoading;

  if (isLoading && mode === "draft") {
    btnText.textContent = "Transmitting...";
    btnLoader.classList.remove("hidden");
  } else if (!isLoading && mode === "draft") {
    btnText.textContent = "Draft Dispatch";
    btnLoader.classList.add("hidden");
  }
}

function showError(message) {
  const errorBox = document.getElementById("errorBox");
  errorBox.textContent = message;
  errorBox.classList.remove("hidden");
  errorBox.scrollIntoView({ behavior: "smooth", block: "center" });
}

function hideError() {
  const errorBox = document.getElementById("errorBox");
  errorBox.classList.add("hidden");
  errorBox.textContent = "";
}

function renderMarkdown(element, markdown) {
  // LLM output can include text scraped from the web, so the generated HTML
  // is sanitized before insertion. Without DOMPurify, fall back to plain text.
  if (typeof marked !== "undefined" && typeof DOMPurify !== "undefined") {
    element.innerHTML = DOMPurify.sanitize(marked.parse(markdown || ""));
  } else {
    element.innerText = markdown || "";
  }
}

function showWorkflow(data) {
  const section = document.getElementById("workflowSection");
  const reasoning = document.getElementById("supervisorReasoning");
  const chips = document.getElementById("agentChips");
  const guardrailBadge = document.getElementById("guardrailBadge");

  reasoning.textContent = data.supervisor_reasoning || "Supervisor routing completed.";
  chips.innerHTML = "";

  (data.selected_agents || []).forEach((agent) => {
    const chip = document.createElement("span");
    chip.className = "agent-chip";
    chip.textContent = AGENT_LABELS[agent] || agent;
    chips.appendChild(chip);
  });

  if (data.guardrail_allowed === false) {
    guardrailBadge.textContent = "Guardrail blocked";
    guardrailBadge.classList.add("blocked");
  } else {
    guardrailBadge.textContent = "Guardrail passed";
    guardrailBadge.classList.remove("blocked");
  }

  section.classList.remove("hidden");
}

function showResult(answer, threadId, isDraft = false) {
  latestAnswerMarkdown = answer || "";

  const resultSection = document.getElementById("resultSection");
  const resultBox = document.getElementById("resultBox");
  const threadInfo = document.getElementById("threadInfo");
  const resultTitle = document.getElementById("resultTitle");

  renderMarkdown(resultBox, latestAnswerMarkdown);
  threadInfo.textContent = `Dispatch No: ${threadId}`;
  resultTitle.textContent = isDraft ? "Draft Dispatch" : "Final Dispatch Received";
  resultSection.classList.remove("hidden");

  resultSection.scrollIntoView({
    behavior: "smooth",
    block: "start"
  });
}

function showApproval(data) {
  waitingForApproval = true;
  const section = document.getElementById("approvalSection");
  const approvalRequest = document.getElementById("approvalRequest");
  approvalRequest.textContent = data.approval_request ||
    "Approve the draft or send back feedback before the final dispatch is typed out.";
  section.classList.remove("hidden");
}

function showClarification(data) {
  waitingForClarification = true;
  document.getElementById("clarifyQuestion").textContent =
    data.clarification_question || data.answer || "Could you share a few more details?";
  document.getElementById("resultSection").classList.add("hidden");
  const section = document.getElementById("clarifySection");
  section.classList.remove("hidden");
  section.scrollIntoView({ behavior: "smooth", block: "center" });
  document.getElementById("clarifyAnswer").focus();
}

function hideClarification() {
  waitingForClarification = false;
  document.getElementById("clarifySection").classList.add("hidden");
  document.getElementById("clarifyAnswer").value = "";
}

// One place that decides what to show for any server response:
// a clarifying question, a draft to review, or the final plan.
function handleWorkflowResponse(data) {
  currentThreadId = data.thread_id;
  showWorkflow(data);

  if (data.requires_clarification) {
    hideApproval();
    showClarification(data);
    return;
  }

  hideClarification();
  if (data.requires_approval) {
    document.getElementById("approvalFeedback").value = "";
    showResult(data.itinerary || data.answer, data.thread_id, true);
    showApproval(data);
  } else {
    hideApproval();
    showResult(data.answer, data.thread_id, false);
  }
}

async function submitClarification() {
  if (isBusy) {
    return;
  }

  hideError();

  if (!currentThreadId || !waitingForClarification) {
    showError("There is no question waiting for an answer.");
    return;
  }

  const answerInput = document.getElementById("clarifyAnswer");
  const answer = answerInput.value.trim();

  if (!answer) {
    showError("Type your answer before sending.");
    answerInput.focus();
    return;
  }

  setLoading(true, "draft");

  try {
    // The question box stays (disabled) until the answer succeeds, so a
    // failed request does not lose what the traveller typed.
    const data = await streamWorkflow(
      "/api/travel/clarify/stream",
      { thread_id: currentThreadId, answer: answer },
      "Planning your trip"
    );
    handleWorkflowResponse(data);
  } catch (error) {
    showError(error.message);
    if (/not waiting for an answer/i.test(error.message)) {
      hideClarification();
    }
  } finally {
    setLoading(false, "draft");
  }
}

function hideApproval() {
  waitingForApproval = false;
  document.getElementById("approvalSection").classList.add("hidden");
  document.getElementById("approvalFeedback").value = "";
}

async function sendMessage() {
  if (isBusy) {
    return;
  }

  hideError();

  if (waitingForApproval) {
    showError("Approve or revise the current draft before starting another dispatch.");
    return;
  }

  const input = document.getElementById("userInput");
  const message = input.value.trim();

  if (!message) {
    showError("Enter your travel request before sending.");
    return;
  }

  // A new dispatch replaces an unanswered clarifying question.
  hideClarification();
  setLoading(true, "draft");

  try {
    document.getElementById("resultSection").classList.add("hidden");
    const data = await streamWorkflow(
      "/api/travel/stream",
      { message: message },
      "Working on your trip"
    );
    handleWorkflowResponse(data);
  } catch (error) {
    showError(error.message);
  } finally {
    setLoading(false, "draft");
  }
}

async function submitApproval(approved) {
  if (isBusy) {
    return;
  }

  hideError();

  if (!currentThreadId || !waitingForApproval) {
    showError("There is no draft waiting for approval.");
    return;
  }

  const feedbackInput = document.getElementById("approvalFeedback");
  const feedback = feedbackInput.value.trim();

  if (!approved && !feedback) {
    showError("Enter revision feedback before requesting changes.");
    feedbackInput.focus();
    return;
  }

  setLoading(true, "approval");

  try {
    const data = await streamWorkflow(
      "/api/travel/approve/stream",
      { thread_id: currentThreadId, approved: approved, feedback: feedback },
      approved ? "Writing your final plan" : "Revising your draft"
    );

    // A revision comes back as a new draft for another review.
    handleWorkflowResponse(data);
  } catch (error) {
    showError(error.message);
    if (/not waiting for approval/i.test(error.message)) {
      hideApproval();
    }
  } finally {
    setLoading(false, "approval");
  }
}

function copyResult() {
  const resultBox = document.getElementById("resultBox");
  const text = resultBox.innerText;

  if (!text) {
    return;
  }

  navigator.clipboard.writeText(text)
    .then(() => {
      const copyBtn = document.querySelector(".copy-btn");
      const oldText = copyBtn.textContent;
      copyBtn.textContent = "Copied";

      setTimeout(() => {
        copyBtn.textContent = oldText;
      }, 1400);
    })
    .catch(() => {
      showError("Could not copy result.");
    });
}

function downloadPDF() {
  const pdfContent = document.getElementById("pdfContent");

  if (!latestAnswerMarkdown || !pdfContent) {
    showError("No travel plan available to download.");
    return;
  }

  const downloadBtn = document.querySelector(".download-btn");
  const oldText = downloadBtn.textContent;
  downloadBtn.textContent = "Preparing...";
  downloadBtn.disabled = true;

  const options = {
    margin: 0.5,
    filename: "ai-travel-plan.pdf",
    image: {
      type: "jpeg",
      quality: 0.98
    },
    html2canvas: {
      scale: 2,
      useCORS: true,
      backgroundColor: "#ffffff"
    },
    jsPDF: {
      unit: "in",
      format: "a4",
      orientation: "portrait"
    },
    pagebreak: {
      mode: ["avoid-all", "css", "legacy"]
    }
  };

  html2pdf()
    .set(options)
    .from(pdfContent)
    .save()
    .then(() => {
      downloadBtn.textContent = oldText;
      downloadBtn.disabled = false;
    })
    .catch(() => {
      downloadBtn.textContent = oldText;
      downloadBtn.disabled = false;
      showError("Could not download PDF.");
    });
}

document.addEventListener("keydown", function(event) {
  if (event.ctrlKey && event.key === "Enter") {
    if (event.target && event.target.id === "approvalFeedback") {
      submitApproval(false);
      return;
    }
    if (event.target && event.target.id === "clarifyAnswer") {
      submitClarification();
      return;
    }
    sendMessage();
  }
});