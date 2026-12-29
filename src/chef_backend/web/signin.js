// Sign-in for the recipe pages (see sessions.py). The password goes to Firebase Auth only;
// the service gets an ID token and answers with a session cookie.
// Keep the SDK version in step with mcp_server/static/login.js.
import { initializeApp } from "https://www.gstatic.com/firebasejs/13.1.0/firebase-app.js";
import {
  initializeAuth,
  inMemoryPersistence,
  signInWithEmailAndPassword,
} from "https://www.gstatic.com/firebasejs/13.1.0/firebase-auth.js";

const form = document.getElementById("sign-in");
const button = form.querySelector("button");
const errorBox = document.getElementById("error");
const { apiKey, appId, projectId, authDomain } = form.dataset;

// One message for everything that could tell whether an address has an account.
const WRONG = "Wrong email or password.";
const MESSAGES = {
  "auth/invalid-credential": WRONG,
  "auth/user-not-found": WRONG,
  "auth/wrong-password": WRONG,
  "auth/user-disabled": WRONG,
  "auth/invalid-email": "That is not a valid email address.",
  "auth/too-many-requests": "Too many attempts. Wait a while and try again.",
  "auth/network-request-failed": "No connection. Check your network and try again.",
  email_not_verified: "Verify your email address in the Chef app first, then try again.",
  anonymous_not_allowed: "Sign in with an email account.",
};

function showError(code) {
  errorBox.textContent = MESSAGES[code] || "Something went wrong. Try again.";
  errorBox.hidden = false;
}

const app = initializeApp({ apiKey, appId, projectId, authDomain });
// Nothing is kept in this origin's storage: the cookie is the session.
const auth = initializeAuth(app, { persistence: inMemoryPersistence });

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  errorBox.hidden = true;
  button.disabled = true;
  try {
    const credential = await signInWithEmailAndPassword(
      auth,
      form.elements.email.value,
      form.elements.password.value,
    );
    const idToken = await credential.user.getIdToken();
    const response = await fetch("/session", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ idToken }),
    });
    if (!response.ok) {
      const payload = await response.json().catch(() => ({}));
      throw { code: payload.detail };
    }
    // This page is served at the recipe's own address, so there is no target to pass on.
    window.location.reload();
  } catch (error) {
    showError(error && error.code);
    button.disabled = false;
  }
});

button.disabled = false;
