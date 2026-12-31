// Creating an account. Signing in comes afterwards, on /signin, once the address is verified.
import {
  authFor,
  createUserWithEmailAndPassword,
  onSubmit,
  sendEmailVerification,
  showDone,
  signOut,
} from "/firebase.js";

const form = document.getElementById("sign-up");
const auth = authFor(form);

const WEAK = "Choose a longer or stronger password.";
const MESSAGES = {
  "auth/weak-password": WEAK,
  "auth/password-does-not-meet-requirements": WEAK,
};

onSubmit(form, MESSAGES, async (fields) => {
  try {
    const credential = await createUserWithEmailAndPassword(
      auth,
      fields.email.value,
      fields.password.value,
    );
    // The account exists from here on, so a failure to send is not a failure to create:
    // signing in offers to send it again.
    await sendEmailVerification(credential.user).catch(() => {});
    await signOut(auth);
  } catch (error) {
    // An address that has an account gets the same answer as a new one.
    if (error.code !== "auth/email-already-in-use") throw error;
  }
  form.reset();
  showDone(form);
});
