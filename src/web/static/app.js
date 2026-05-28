const form = document.querySelector("#infer-form");
const filesInput = document.querySelector("#files");
const statusNode = document.querySelector("#status");
const summaryNode = document.querySelector("#summary");
const resultsNode = document.querySelector("#results");
const summaryTemplate = document.querySelector("#summary-template");
const resultTemplate = document.querySelector("#result-template");

function setStatus(text) {
  statusNode.textContent = text;
}

function formatSeconds(value) {
  return `${value.toFixed(2)} s`;
}

function renderSummary(payload) {
  summaryNode.classList.remove("empty");
  summaryNode.innerHTML = "<h2>本次推理摘要</h2>";
  const fragment = summaryTemplate.content.cloneNode(true);
  const summary = payload.request_summary;
  fragment.querySelector('[data-key="total_images"]').textContent = summary.total_images;
  fragment.querySelector('[data-key="detected_images"]').textContent = `${summary.detected_images} / ${summary.total_images}`;
  fragment.querySelector('[data-key="elapsed_seconds"]').textContent = formatSeconds(summary.elapsed_seconds);
  fragment.querySelector('[data-key="avg_seconds_per_image"]').textContent = formatSeconds(summary.avg_seconds_per_image);

  const evaluationNode = fragment.querySelector('[data-role="evaluation"]');
  if (payload.evaluation.available) {
    evaluationNode.innerHTML = `
      <strong>带标注图片的实验指标</strong>
      <p>整牌准确率 ${payload.evaluation.plate_accuracy.toFixed(2)}%，字符准确率 ${payload.evaluation.char_accuracy.toFixed(2)}%，CER ${payload.evaluation.cer.toFixed(4)}，检测召回 ${payload.evaluation.detection_recall.toFixed(2)}%。</p>
    `;
  } else {
    evaluationNode.innerHTML = `
      <strong>当前只做推理，不做准确率评估</strong>
      <p>上传图片文件名不含 CCPD 标注时，页面只展示识别结果和耗时，不计算准确率。</p>
    `;
  }
  summaryNode.appendChild(fragment);
}

function renderDetections(container, detections) {
  container.innerHTML = "";
  if (!detections.length) {
    container.innerHTML = '<div class="detection-item"><div class="detection-meta">未检测到车牌。</div></div>';
    return;
  }

  detections.forEach((det, index) => {
    const wrapper = document.createElement("div");
    wrapper.className = "detection-item";
    wrapper.innerHTML = `
      <div class="detection-title">
        <strong>#${index + 1} ${det.plate || "空结果"}</strong>
        <span>${(det.confidence * 100).toFixed(1)}%</span>
      </div>
      <div class="detection-meta">
        raw=${det.raw_text || "-"} | crop=${det.crop_variant} | det=${det.det_confidence.toFixed(3)} | rec=${det.rec_confidence.toFixed(3)} | seq=${det.sequence_score.toFixed(3)} | mode_valid=${det.plate_mode_valid}
      </div>
    `;
    if (det.beam_candidates && det.beam_candidates.length) {
      const list = document.createElement("div");
      list.className = "candidate-list";
      det.beam_candidates.forEach((candidate) => {
        const pill = document.createElement("span");
        pill.className = "candidate-pill";
        pill.textContent = `${candidate.text || "空"} (${candidate.score.toFixed(2)})`;
        list.appendChild(pill);
      });
      wrapper.appendChild(list);
    }
    container.appendChild(wrapper);
  });
}

function renderResults(payload) {
  resultsNode.innerHTML = "";
  payload.results.forEach((item) => {
    const fragment = resultTemplate.content.cloneNode(true);
    fragment.querySelector('[data-key="filename"]').textContent = item.filename;
    fragment.querySelector('[data-key="best_plate"]').textContent = item.best_plate || "未识别到车牌";

    const badge = fragment.querySelector('[data-key="status"]');
    badge.textContent = item.status === "detected" ? "detected" : "missed";
    badge.classList.add(item.status === "detected" ? "detected" : "missed");

    fragment.querySelector('img[data-key="original_url"]').src = item.original_url;
    fragment.querySelector('img[data-key="visualization_url"]').src = item.visualization_url;

    renderDetections(fragment.querySelector('[data-role="detections"]'), item.detections);
    resultsNode.appendChild(fragment);
  });
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!filesInput.files.length) {
    setStatus("请先选择至少一张图片。");
    return;
  }

  const formData = new FormData();
  Array.from(filesInput.files).forEach((file) => formData.append("files", file));

  setStatus(`正在推理 ${filesInput.files.length} 张图片...`);
  resultsNode.innerHTML = "";

  try {
    const response = await fetch("/api/infer", {
      method: "POST",
      body: formData,
    });
    const payload = await response.json();
    if (!response.ok) {
      throw new Error(payload.detail || "推理失败");
    }
    renderSummary(payload);
    renderResults(payload);
    setStatus(`完成：${payload.request_summary.total_images} 张图，平均 ${payload.request_summary.avg_seconds_per_image.toFixed(2)} 秒/张`);
  } catch (error) {
    setStatus(`失败：${error.message}`);
    summaryNode.classList.add("empty");
    summaryNode.innerHTML = "<h2>本次推理摘要</h2><p>推理失败，请检查权重路径、依赖环境或服务器显卡配置。</p>";
  }
});

