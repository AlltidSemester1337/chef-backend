// Sign-in (see sessions.py). The service gets an ID token and answers with a session cookie.
import {
  authFor,
  onSubmit,
  sendEmailVerification,
  showError,
  signInWithEmailAndPassword,
} from "/firebase.js";

const form = document.getElementById("sign-in");
const unverified = document.getElementById("unverified");
const resend = document.getElementById("resend");
const resent = document.getElementById("resent");
const auth = authFor(form);

// One message for everything that could tell whether an address has an account.
const WRONG = "Wrong email or password.";
const MESSAGES = {
  "auth/invalid-credential": WRONG,
  "auth/user-not-found": WRONG,
  "auth/wrong-password": WRONG,
  "auth/user-disabled": WRONG,
  email_not_verified:
    "Verify your email address first: open the link we emailed you, then sign in again.",
  anonymous_not_allowed: "Sign in with an email account.",
};

onSubmit(form, MESSAGES, async (fields) => {
  unverified.hidden = true;
  resent.textContent = "";
  const credential = await signInWithEmailAndPassword(
    auth,
    fields.email.value,
    fields.password.value,
  );
  // A token from a sign-in after the address was verified says so; the service checks it.
  const idToken = await credential.user.getIdToken();
  const response = await fetch("/session", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ idToken }),
  });
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}));
    // Only offered after the right password, so it says nothing to anyone else.
    if (payload.detail === "email_not_verified") {
      unverified.hidden = false;
      resend.disabled = false;
    }
    throw { code: payload.detail };
  }
  // At a recipe's address, show the recipe; otherwise the start page. The target is never
  // taken from the request.
  if (form.dataset.then === "reload") window.location.reload();
  else window.location.replace("/");
});

resend.addEventListener("click", async () => {
  resend.disabled = true;
  resent.textContent = "";
  document.getElementById("error").hidden = true;
  try {
    await sendEmailVerification(auth.currentUser);
    resent.textContent = "We sent a new verification email. Open the link, then sign in again.";
  } catch (error) {
    showError(error && error.code, MESSAGES);
    resend.disabled = false;
  }
});
