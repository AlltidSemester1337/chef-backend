// Firebase Auth for the pages with a form. The password goes to Firebase Auth only.
// Keep the SDK version in step with mcp_server/static/login.js.
import { initializeApp } from "https://www.gstatic.com/firebasejs/13.1.0/firebase-app.js";
import {
  connectAuthEmulator,
  initializeAuth,
  inMemoryPersistence,
} from "https://www.gstatic.com/firebasejs/13.1.0/firebase-auth.js";

export {
  createUserWithEmailAndPassword,
  sendEmailVerification,
  sendPasswordResetEmail,
  signInWithEmailAndPassword,
  signOut,
} from "https://www.gstatic.com/firebasejs/13.1.0/firebase-auth.js";

export const INVALID_EMAIL = "That is not a valid email address.";
export const COMMON_MESSAGES = {
  "auth/invalid-email": INVALID_EMAIL,
  "auth/too-many-requests": "Too many attempts. Wait a while and try again.",
  "auth/network-request-failed": "No connection. Check your network and try again.",
};

/** Auth for the project named in the form's data attributes. */
export function authFor(form) {
  const { apiKey, appId, projectId, authDomain, emulator } = form.dataset;
  const app = initializeApp({ apiKey, appId, projectId, authDomain });
  // Nothing is kept in this origin's storage: the cookie is the session.
  const auth = initializeAuth(app, { persistence: inMemoryPersistence });
  // Set by the service for local runs only. The warning banner would break the CSP.
  if (emulator) connectAuthEmulator(auth, emulator, { disableWarnings: true });
  // The language of the emails Firebase sends.
  auth.languageCode = "en";
  return auth;
}

export function showError(code, messages) {
  const box = document.getElementById("error");
  box.textContent =
    messages[code] || COMMON_MESSAGES[code] || "Something went wrong. Try again.";
  box.hidden = false;
}

/** Runs `send` on submit, one at a time. */
export function onSubmit(form, messages, send) {
  const button = form.querySelector("button");
  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    document.getElementById("error").hidden = true;
    button.disabled = true;
    try {
      await send(form.elements);
    } catch (error) {
      showError(error && error.code, messages);
      button.disabled = false;
    }
  });
  button.disabled = false;
}

/** Replaces the form with the page's answer, and moves focus there so it is read out. */
export function showDone(form) {
  form.hidden = true;
  const done = document.getElementById("done");
  done.hidden = false;
  done.focus();
}
