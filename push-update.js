const { execSync } = require("child_process");
const fs = require("fs");
const GIT_EXE = "C:/Program Files/Git/cmd/git.exe";
const PROJ_DIR = "C:\\Users\\hp\\Projects\\ai-antenna-optimizer";
const msgFile = PROJ_DIR + "\\__commit_msg3.txt";
fs.writeFileSync(msgFile, "docs: rewrite project description - emphasize AI Agent development", "utf-8");
execSync('"' + GIT_EXE + '" -C "' + PROJ_DIR + '" add PROJECT_DESCRIPTION.md', { encoding: "utf-8" });
execSync('"' + GIT_EXE + '" -C "' + PROJ_DIR + '" commit -F "' + msgFile + '"', { encoding: "utf-8" });

// Push
const result = execSync('"' + GIT_EXE + '" -C "' + PROJ_DIR + '" push -u origin main', {
    encoding: "utf-8",
    env: {
        ...process.env,
        GIT_SSH_COMMAND: "ssh -o StrictHostKeyChecking=no -i C:/sshkeys/id_ed25519 -o UserKnownHostsFile=C:/sshkeys/known_hosts",
    },
});
console.log(result);
fs.unlinkSync(msgFile);
console.log("Push OK");
