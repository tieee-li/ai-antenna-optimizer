/**
 * git-push.js - 推送到 GitHub 远程仓库
 * 
 * 前置条件:
 *   1. 在 GitHub 上创建仓库 ai-antenna-optimizer (不勾选 README 等)
 *   2. 将 C:\sshkeys\id_ed25519.pub 的内容添加到 
 *      https://github.com/settings/ssh/new
 */

const { execSync } = require("child_process");

const GIT_EXE = "C:/Program Files/Git/cmd/git.exe";
const PROJ_DIR = "C:\\Users\\hp\\Projects\\ai-antenna-optimizer";
const GITHUB_USER = "tieee-li";
const REPO_NAME = "ai-antenna-optimizer";
const REMOTE_URL = `git@github.com:${GITHUB_USER}/${REPO_NAME}.git`;

function runGit(args, options = {}) {
    const cmd = `"${GIT_EXE}" ${args}`;
    console.log(`[git] ${args}`);
    try {
        const result = execSync(cmd, {
            encoding: "utf-8",
            cwd: PROJ_DIR,
            stdio: options.silent ? "pipe" : "inherit",
            timeout: 120000,
            env: {
                ...process.env,
                GIT_SSH_COMMAND: `ssh -o StrictHostKeyChecking=no -i C:/sshkeys/id_ed25519 -o UserKnownHostsFile=C:/sshkeys/known_hosts`,
            },
        });
        return result ? result.trim() : "";
    } catch (e) {
        console.error(`[ERROR] ${e.message}`);
        return null;
    }
}

function main() {
    console.log("=== 推送到 GitHub ===\n");

    // Add remote
    runGit(`remote add origin ${REMOTE_URL}`);

    // Push
    console.log("\n正在推送到 GitHub...");
    const result = runGit("push -u origin main");
    
    if (result !== null) {
        console.log("\n✅ 推送成功!");
        console.log(`\n远程仓库: https://github.com/${GITHUB_USER}/${REPO_NAME}`);
    } else {
        console.log("\n❌ 推送失败，请检查:");
        console.log("  1. 是否已在 GitHub 创建仓库?");
        console.log("  2. 是否已添加 SSH 公钥到 GitHub?");
        console.log("  3. 公钥路径: C:\\sshkeys\\id_ed25519.pub");
    }
}

main();
