const $ = (id) => document.getElementById(id);
const cameraIds = ["1", "2"];
const cameras = Object.fromEntries(cameraIds.map((id) => [id, {
  video: $(`source-video-${id}`), feed: $(`annotated-feed-${id}`),
  stream: null, running: false, session: 0, deviceId: "", token: ""
}]));
let people = [], capturedImage = null, scan = null;
const scanSteps = [
  "Look straight at the camera.",
  "Turn your face slightly to your left.",
  "Turn your face slightly to your right.",
  "Tilt your chin slightly up.",
  "Tilt your chin slightly down."
];

function message(text, success = false) {
  $("message").textContent = text;
  $("message").classList.toggle("success", success);
}
async function responseJson(response) {
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
  return data;
}
function renderPeople() {
  $("saved-count").textContent = people.length;
  const select = $("person-select"), chosen = select.value;
  select.replaceChildren(new Option("New person", ""));
  for (const person of people) select.add(new Option(`${person.name} (${person.samples} images)`, String(person.id)));
  if (people.some((p) => String(p.id) === chosen)) select.value = chosen;
  const list = $("people-list");
  list.replaceChildren();
  if (!people.length) {
    const empty = document.createElement("div");
    empty.className = "empty-list";
    empty.textContent = "No people enrolled yet. Capture a face image above.";
    list.append(empty);
  }
  for (const person of people) {
    const card = document.createElement("div"); card.className = "person-card";
    const image = document.createElement("img"); image.src = person.image_url; image.alt = `Photo of ${person.name}`;
    const name = document.createElement("strong"); name.textContent = `${person.name} · ${person.samples} images`;
    const add = document.createElement("button"); add.type = "button"; add.textContent = "Add images";
    add.addEventListener("click", () => { if (scan) return; select.value = String(person.id); syncNameField(); $("person-image").focus(); });
    const remove = document.createElement("button"); remove.type = "button"; remove.textContent = "Delete";
    remove.addEventListener("click", async () => {
      if (scan) { message("Finish or stop the scan before deleting a person."); return; }
      if (!confirm(`Delete ${person.name} and all enrolled images?`)) return;
      try { await responseJson(await fetch(`/api/people/${person.id}`, {method: "DELETE"})); await loadPeople(); message(`${person.name} deleted.`, true); }
      catch (error) { message(error.message); }
    });
    const details = document.createElement("span"); details.className = "person-meta";
    details.textContent = `P-${person.id} · ${person.role} · ${person.enabled ? "Recognition enabled" : "Disabled"}`;
    const role = document.createElement("select"); role.setAttribute("aria-label", `Role for ${person.name}`);
    for (const value of ["unclassified", "employee", "visitor"]) role.add(new Option(value, value));
    role.value = person.role;
    const reference = document.createElement("input"); reference.maxLength = 80;
    reference.value = person.reference; reference.placeholder = "Employee or visitor reference";
    reference.setAttribute("aria-label", `Reference for ${person.name}`);
    const enabled = document.createElement("input"); enabled.type = "checkbox"; enabled.checked = person.enabled;
    const enabledLabel = document.createElement("label"); enabledLabel.append(enabled, " Recognition enabled");
    const save = document.createElement("button"); save.type = "button"; save.textContent = "Save details";
    save.addEventListener("click", async () => {
      if (scan) { message("Finish the scan before changing a person's details."); return; }
      save.disabled = true;
      try {
        await responseJson(await fetch(`/api/people/${person.id}`, {method: "PATCH",
          headers: {"Content-Type": "application/json"},
          body: JSON.stringify({role: role.value, reference: reference.value, enabled: enabled.checked})}));
        await loadPeople(); message("Details saved. Fresh face evidence is required for this person.", true);
      } catch (error) { message(error.message); } finally { save.disabled = false; }
    });
    card.append(image, name, details, role, reference, enabledLabel, save, add, remove);
    if (person.role === "visitor") {
      const status = document.createElement("span"); status.className = "person-meta";
      status.textContent = person.visit_id
        ? `Visit V-${person.visit_id} · expires ${new Date(person.visit_expires_at).toLocaleString()}`
        : "No active visit";
      const hours = document.createElement("input"); hours.type = "number"; hours.min = "1"; hours.max = "24"; hours.value = "12";
      hours.setAttribute("aria-label", `Visit duration in hours for ${person.name}`);
      const hoursLabel = document.createElement("label"); hoursLabel.append("Visit hours ", hours);
      hoursLabel.hidden = Boolean(person.visit_id);
      const visit = document.createElement("button"); visit.type = "button";
      visit.textContent = person.visit_id ? "Check out" : "Check in";
      visit.disabled = !person.enabled;
      visit.addEventListener("click", async () => {
        if (scan) { message("Finish the scan before changing a visit."); return; }
        visit.disabled = true;
        try {
          await responseJson(await fetch(`/api/people/${person.id}/visit`, {method: "POST",
            headers: {"Content-Type": "application/json"}, body: JSON.stringify({
              action: person.visit_id ? "check_out" : "check_in", hours: Number(hours.value)})}));
          await loadPeople(); message("Visit updated.", true);
        } catch (error) { message(error.message); } finally { visit.disabled = !person.enabled; }
      });
      card.append(status, hoursLabel, visit);
    }
    list.append(card);
  }
}
function syncNameField() {
  const existing = Boolean($("person-select").value);
  const selected = people.find((p) => String(p.id) === $("person-select").value);
  if (selected) {
    $("person-name").value = selected.name;
    $("person-role").value = selected.role;
    $("person-reference").value = selected.reference;
  }
  $("person-name").disabled = existing || Boolean(scan);
  $("person-name").required = !existing;
  $("person-role").disabled = existing || Boolean(scan);
  $("person-reference").disabled = existing || Boolean(scan);
}
async function loadPeople() { people = await responseJson(await fetch("/api/people")); renderPeople(); syncNameField(); }

async function refreshCameraOptions() {
  const devices = (await navigator.mediaDevices.enumerateDevices())
    .filter((d) => d.kind === "videoinput" && d.deviceId && d.deviceId !== "default");
  for (const id of cameraIds) {
    const select = $(`camera-select-${id}`);
    const previous = select.value || cameras[id].deviceId;
    select.replaceChildren(new Option(id === "1" ? "Default camera" : "Select second camera", ""));
    devices.forEach((device, index) => select.add(new Option(device.label || `Camera ${index + 1}`, device.deviceId)));
    if (devices.some((device) => device.deviceId === previous)) select.value = previous;
    else if (id === "2" && devices.length > 1) {
      const firstId = cameras["1"].deviceId || $("camera-select-1").value || devices[0].deviceId;
      select.value = devices.find((device) => device.deviceId !== firstId)?.deviceId || "";
    }
  }
  $("camera-help").textContent = devices.length >= 2
    ? `${devices.length} cameras found. Choose a different device in each panel.`
    : devices.length === 1
      ? "One camera is visible. Press Find cameras to grant access, or connect a second camera."
      : "No selectable cameras yet. Press Find cameras and allow browser access.";
  return devices.length;
}
async function discoverCameras() {
  const button = $("find-cameras");
  button.disabled = true;
  let temporary = null;
  try {
    // Browsers may hide device IDs and labels until camera permission is granted.
    if (!cameraIds.some((id) => cameras[id].running)) {
      temporary = await navigator.mediaDevices.getUserMedia({video: true, audio: false});
    }
    const count = await refreshCameraOptions();
    message(count ? `${count} camera ${count === 1 ? "device" : "devices"} found.` : "No cameras found. Check connections and browser permissions.", count > 0);
  } catch (error) {
    message(`Could not find cameras: ${error.message}`);
  } finally {
    if (temporary) temporary.getTracks().forEach((track) => track.stop());
    button.disabled = false;
  }
}
function updateEnrollmentCameras() {
  const select = $("enrollment-camera"), chosen = select.value;
  select.replaceChildren(new Option("Start a camera to capture", ""));
  for (const id of cameraIds) if (cameras[id].running) select.add(new Option(`Camera ${id}`, id));
  select.value = cameras[chosen]?.running ? chosen : cameraIds.find((id) => cameras[id].running) || "";
  $("capture-person").disabled = !select.value || Boolean(scan);
  $("start-scan").disabled = !select.value || Boolean(scan);
}
async function stopCamera(id) {
  const camera = cameras[id];
  const token = camera.token; camera.token = "";
  camera.session++; camera.running = false;
  if (camera.stream) camera.stream.getTracks().forEach((track) => track.stop());
  camera.stream = null; camera.deviceId = ""; camera.video.srcObject = null;
  $(`start-camera-${id}`).disabled = false; $(`stop-camera-${id}`).disabled = true;
  $(`camera-select-${id}`).disabled = false;
  $(`camera-status-${id}`).classList.remove("on"); $(`camera-status-${id}`).querySelector(".status-text").textContent = "Camera off";
  camera.feed.hidden = true; camera.feed.removeAttribute("src");
  $(`feed-placeholder-${id}`).hidden = false; $(`people-count-${id}`).textContent = "0 people visible";
  $(`tracks-${id}`).replaceChildren();
  updateEnrollmentCameras();
  if (token) {
    try { await fetch(`/api/stop?camera=${id}`, {method: "POST", headers: {"X-Camera-Session": token}, keepalive: true}); }
    catch (_) { /* The server lease also expires after inactivity. */ }
  }
}
async function startCamera(id) {
  const camera = cameras[id], selected = $(`camera-select-${id}`).value;
  const other = cameras[id === "1" ? "2" : "1"];
  if (id === "2" && !selected) { message("Choose the second camera device first."); return; }
  if (other.running && selected && selected === other.deviceId) { message("Choose a different device for Camera 2."); return; }
  const stopping = stopCamera(id);
  const ownSession = camera.session;
  $(`start-camera-${id}`).disabled = true;
  $(`stop-camera-${id}`).disabled = false;
  $(`camera-select-${id}`).disabled = true;
  try {
    await stopping;
    if (ownSession !== camera.session) return;
    const options = {width: {ideal: 640}, height: {ideal: 480}};
    if (selected) options.deviceId = {exact: selected};
    const acquired = await navigator.mediaDevices.getUserMedia({video: options, audio: false});
    if (ownSession !== camera.session) { acquired.getTracks().forEach((track) => track.stop()); return; }
    camera.stream = acquired;
    camera.deviceId = camera.stream.getVideoTracks()[0].getSettings().deviceId || selected;
    if (other.running && camera.deviceId && camera.deviceId === other.deviceId) {
      throw new Error("That device is already being used by the other camera panel.");
    }
    camera.video.srcObject = camera.stream;
    await camera.video.play();
    if (ownSession !== camera.session) return;
    const reset = await responseJson(await fetch(`/api/reset?camera=${id}`, {method: "POST"}));
    if (ownSession !== camera.session) {
      await fetch(`/api/stop?camera=${id}`, {method: "POST", headers: {"X-Camera-Session": reset.session}});
      return;
    }
    camera.token = reset.session;
    camera.running = true;
    $(`camera-select-${id}`).disabled = false;
    $(`camera-status-${id}`).classList.add("on"); $(`camera-status-${id}`).querySelector(".status-text").textContent = "Camera live";
    updateEnrollmentCameras();
    refreshCameraOptions().catch((error) => message(`Could not refresh camera list: ${error.message}`));
    message(`Camera ${id} started.`, true);
    processLoop(id, camera.session);
  } catch (error) {
    if (ownSession === camera.session) { stopCamera(id); message(`Could not start Camera ${id}: ${error.message}`); }
  }
}
function cameraBlob(id) {
  const video = cameras[id].video;
  const canvas = document.createElement("canvas");
  canvas.width = Math.min(video.videoWidth || 640, 640);
  canvas.height = Math.round(canvas.width * (video.videoHeight || 480) / (video.videoWidth || 640));
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
  return new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.85));
}
async function processLoop(id, ownSession) {
  const camera = cameras[id];
  while (camera.running && ownSession === camera.session) {
    try {
      const blob = await cameraBlob(id);
      if (!blob || !camera.running || ownSession !== camera.session) break;
      const result = await responseJson(await fetch(`/api/frame?camera=${id}`, {
        method: "POST", headers: {"Content-Type": "image/jpeg", "X-Camera-Session": camera.token}, body: blob
      }));
      if (!camera.running || ownSession !== camera.session) break;
      camera.feed.src = result.frame; camera.feed.hidden = false;
      $(`feed-placeholder-${id}`).hidden = true;
      $(`people-count-${id}`).textContent = `${result.count} ${result.count === 1 ? "person" : "people"} visible`;
      const list = $(`tracks-${id}`); list.replaceChildren();
      for (const track of result.tracks) {
        const item = document.createElement("li"); item.className = track.role;
        const evidence = track.evidence === "face_confirmed" ? "Face match" : track.evidence === "tracked" ? "Tracked estimate" : "Identity unknown";
        const visit = track.role === "visitor" ? (track.visit_id ? ` · Visit V-${track.visit_id}` : " · No active visit") : "";
        item.textContent = `${track.name} · ${track.role} · ${evidence}${visit}`;
        list.append(item);
      }
    } catch (error) {
      if (ownSession === camera.session) { message(`Camera ${id} tracking stopped: ${error.message}`); stopCamera(id); }
      break;
    }
    await new Promise((resolve) => setTimeout(resolve, 80));
  }
}
async function uploadImage(image, personId, name) {
  if (!image) throw new Error("Choose or capture an image first.");
  const form = new FormData();
  if (personId) form.append("person_id", personId);
  else {
    form.append("name", name);
    form.append("role", $("person-role").value);
    form.append("reference", $("person-reference").value.trim());
  }
  form.append("image", image, image.name || "camera.jpg");
  return responseJson(await fetch("/api/people", {method: "POST", body: form}));
}
async function saveImage(image) {
  if (scan) { message("Finish or stop the scan before saving a separate image."); return; }
  try {
    const person = await uploadImage(image, $("person-select").value, $("person-name").value.trim());
    capturedImage = null; $("person-image").value = "";
    await loadPeople(); $("person-select").value = String(person.id); syncNameField();
    message(`${person.name}: ${person.samples} face images saved. Capture more angles for better matching.`, true);
  } catch (error) { message(error.message); }
}
function renderScan() {
  const active = Boolean(scan);
  $("scan-panel").hidden = !active;
  $("person-select").disabled = active;
  $("person-image").disabled = active;
  $("enrollment-camera").disabled = active;
  $("capture-person").disabled = active || !cameras[$("enrollment-camera").value]?.running;
  $("start-scan").disabled = active || !cameras[$("enrollment-camera").value]?.running;
  $("add-person-form").querySelector('button[type="submit"]').disabled = active;
  syncNameField();
  if (!active) return;
  $("scan-progress").textContent = `View ${scan.step + 1} of ${scanSteps.length} - ${scanSteps.length - scan.step} left`;
  $("scan-instruction").textContent = scanSteps[scan.step];
  $("scan-capture").disabled = scan.busy;
  $("scan-cancel").disabled = scan.busy;
}
$("start-scan").addEventListener("click", () => {
  const cameraId = $("enrollment-camera").value;
  const personId = $("person-select").value;
  const name = $("person-name").value.trim();
  if (!cameraId || !cameras[cameraId].running) { message("Start and select a camera first."); return; }
  if (!personId && !name) { message("Enter the new person's name before starting the scan."); $("person-name").focus(); return; }
  scan = {cameraId, personId, name, step: 0, busy: false};
  renderScan();
  message("Follow each prompt and capture five different views.", true);
});
$("scan-cancel").addEventListener("click", () => {
  if (!scan || scan.busy) return;
  const saved = scan.step;
  scan = null; renderScan();
  message(saved ? `Scan stopped. ${saved} accepted ${saved === 1 ? "view remains" : "views remain"} saved.` : "Scan stopped.", saved > 0);
});
$("scan-capture").addEventListener("click", async () => {
  if (!scan || scan.busy) return;
  if (!cameras[scan.cameraId].running) { message(`Restart Camera ${scan.cameraId} to continue this scan.`); return; }
  scan.busy = true; renderScan();
  try {
    const image = await cameraBlob(scan.cameraId);
    const person = await uploadImage(image, scan.personId, scan.name);
    scan.personId = String(person.id);
    scan.step++;
    try {
      await loadPeople();
      $("person-select").value = scan.personId;
    } catch (error) {
      message(`View saved, but the people list could not refresh: ${error.message}`);
    }
    if (scan.step === scanSteps.length) {
      scan = null; renderScan();
      message(`${person.name}: multi-angle scan complete. ${scanSteps.length} views saved.`, true);
    } else {
      message(`View saved. ${scanSteps.length - scan.step} to go.`, true);
    }
  } catch (error) {
    message(`${error.message} Adjust your position and capture this angle again.`);
  } finally {
    if (scan) { scan.busy = false; renderScan(); }
  }
});
for (const id of cameraIds) {
  $(`start-camera-${id}`).addEventListener("click", () => startCamera(id));
  $(`stop-camera-${id}`).addEventListener("click", () => stopCamera(id));
  $(`camera-select-${id}`).addEventListener("change", () => { if (cameras[id].running) startCamera(id); });
}
$("person-select").addEventListener("change", () => {
  if (!$("person-select").value) {
    $("person-name").value = "";
    $("person-role").value = "visitor";
    $("person-reference").value = "";
  }
  syncNameField();
});
$("find-cameras").addEventListener("click", discoverCameras);
$("person-image").addEventListener("change", () => {
  capturedImage = null;
  $("selected-image").textContent = $("person-image").files[0]?.name || "Choose or capture an image.";
});
$("capture-person").addEventListener("click", async () => {
  const id = $("enrollment-camera").value;
  if (!id || !cameras[id].running) { message("Start and select a camera first."); return; }
  capturedImage = await cameraBlob(id);
  await saveImage(capturedImage);
});
$("add-person-form").addEventListener("submit", async (event) => {
  event.preventDefault(); await saveImage(capturedImage || $("person-image").files[0]);
});
window.addEventListener("beforeunload", () => cameraIds.forEach(stopCamera));
loadPeople().catch((error) => message(`Could not load saved people: ${error.message}`));
if (navigator.mediaDevices?.getUserMedia) refreshCameraOptions().catch((error) => message(`Could not list cameras: ${error.message}`));
else message("This browser does not support webcam access on this page.");

async function loadSightings() {
  try {
    const sightings = await responseJson(await fetch("/api/sightings"));
    const body = $("sightings-body"); body.replaceChildren();
    for (const sighting of sightings) {
      const row = document.createElement("tr");
      for (const text of [`${sighting.name} (P-${sighting.person_id})`, sighting.role,
        `Camera ${sighting.camera}`, new Date(sighting.first_seen).toLocaleString(),
        new Date(sighting.last_seen).toLocaleString(),
        sighting.last_face_seen ? new Date(sighting.last_face_seen).toLocaleString() : "None in this observation",
        sighting.evidence === "face_confirmed" ? "Face match" : "Tracked estimate"]) {
        const cell = document.createElement("td"); cell.textContent = text; row.append(cell);
      }
      body.append(row);
    }
    $("sightings-status").textContent = sightings.length ? `Updated ${new Date().toLocaleTimeString()}` : "No recognized sightings yet.";
  } catch (error) { $("sightings-status").textContent = `Could not refresh sightings: ${error.message}`; }
}
$("refresh-sightings").addEventListener("click", loadSightings);
loadSightings();
setInterval(() => { if (!document.hidden) loadSightings(); }, 10000);
