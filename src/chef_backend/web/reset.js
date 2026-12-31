// Forgotten password: Firebase emails a link to its own page for choosing a new one.
import { authFor, onSubmit, sendPasswordResetEmail, showDone } from "/firebase.js";

const form = document.getElementById("reset");
const auth = authFor(form);

onSubmit(form, {}, async (fields) => {
  try {
    await sendPasswordResetEmail(auth, fields.email.value);
  } catch (error) {
    // An unknown address gets the same answer as a known one.
    if (error.code !== "auth/user-not-found") throw error;
  }
  showDone(form);
});
