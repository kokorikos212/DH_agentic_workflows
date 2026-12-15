import React, { useEffect, useState } from 'react';
import {
  ArrowRight,
  Eye,
  EyeOff,
  Loader2,
  Lock,
  Mail,
  Shield,
  Sparkles,
  User,
  Vote,
} from 'lucide-react';
import { api } from '../api';
import { STATIC_DEMO, apiFetch, setSessionToken } from '../apiConfig';

export interface LoggingPageProps {
  onLoginSuccess: (username: string) => void;
  defaultUsername?: string;
}

const DEMO_USERNAME = 'researcher_alpha';
const DEMO_PASSWORD = 'demo1234';

/** The local account the ballot opens pre-addressed to. Quick Demo stays on
 *  the neutral demo researcher; this is only the form's initial value. */
const DEFAULT_USERNAME = 'Panos';

/** Ballot-paper field styling: a hairline form line that picks up the
 *  artwork's blue circuitry when hovered or focused. The outer glow is the
 *  point — it makes the card look like it is receiving the crowd's gesture. */
const FIELD_INPUT =
  'w-full rounded-xl border border-slate-700/80 bg-slate-950/60 py-2 pl-9 pr-3 font-mono text-xs text-slate-100 placeholder:text-slate-600 transition-[border-color,box-shadow,background-color] duration-300 focus:border-sky-400/70 focus:bg-slate-950/80 focus:shadow-[0_0_20px_rgba(59,130,246,0.35)] focus:outline-none hover:border-sky-500/50';

const FIELD_LABEL =
  'mb-1.5 flex items-center gap-2 text-[10px] font-mono uppercase tracking-[0.16em] text-slate-400';

/** The perforated tear line of a ballot, with a punched notch at each edge. */
function Perforation() {
  return (
    <div className="relative flex h-6 items-center" aria-hidden="true">
      <span className="absolute -left-[9px] top-1/2 h-[18px] w-[18px] -translate-y-1/2 rounded-full border border-slate-600/40 bg-[#050a14]" />
      <span className="absolute -right-[9px] top-1/2 h-[18px] w-[18px] -translate-y-1/2 rounded-full border border-slate-600/40 bg-[#050a14]" />
      <span className="mx-6 flex-1 border-t border-dashed border-slate-600/50" />
    </div>
  );
}

export default function LoggingPage({ onLoginSuccess, defaultUsername = DEFAULT_USERNAME }: LoggingPageProps) {
  const [mode, setMode] = useState<'login' | 'register'>('login');

  // Form State
  // The app passes an empty default until a session exists, so fall back to
  // the local account: the ballot always opens pre-addressed to it.
  const [username, setUsername] = useState<string>(
    defaultUsername?.trim() || DEFAULT_USERNAME
  );
  const [email, setEmail] = useState<string>('analyst@talos-discourse.org');
  // The literal four-character value "****", not a display mask: the field is
  // type="password", so it renders as dots either way, and these characters
  // are what the form actually submits.
  const [password, setPassword] = useState<string>('****');
  const [confirmPassword, setConfirmPassword] = useState<string>('••••••••••••');
  const [showPassword, setShowPassword] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string>('');
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [registrationAllowed, setRegistrationAllowed] = useState<boolean>(true);

  useEffect(() => {
    let cancelled = false;
    if (STATIC_DEMO) return;
    apiFetch('/api/health')
      .then(res => (res.ok ? res.json() : null))
      .then(data => {
        if (cancelled || !data) return;
        if (typeof data.registration_allowed === 'boolean') {
          setRegistrationAllowed(data.registration_allowed);
          if (!data.registration_allowed) setMode('login');
        }
      })
      .catch(() => { /* keep local default; login still surfaces errors */ });
    return () => { cancelled = true; };
  }, []);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg('');

    if (!username.trim()) {
      setErrorMsg('Please provide a valid username.');
      return;
    }

    if (mode === 'register') {
      if (!email.trim() || !email.includes('@')) {
        setErrorMsg('Please enter a valid email address.');
        return;
      }
      if (password !== confirmPassword) {
        setErrorMsg('Passwords do not match.');
        return;
      }
    }

    setIsLoading(true);
    try {
      // Real authentication against the Digital_Humanities user enclave
      // (data/users/{uid}) via POST /api/auth
      const res = mode === 'login'
        ? await api.login(username.trim(), password)
        : await api.register(username.trim(), password);
      setIsLoading(false);
      if (!res.ok) {
        setErrorMsg(res.message || 'Authentication failed.');
        return;
      }
      if (res.token) setSessionToken(res.token);
      onLoginSuccess(res.username || username.trim());
    } catch (err) {
      setIsLoading(false);
      setErrorMsg(`Backend unavailable: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  const handleQuickDemo = async () => {
    setUsername(DEMO_USERNAME);
    setPassword('****');
    setIsLoading(true);
    try {
      // Seamless demo access: the dedicated demo profile is created on first
      // use, so the shortcut never touches the owner's own Panos account or
      // depends on that account's private password.
      let res = await api.login(DEMO_USERNAME, DEMO_PASSWORD);
      if (!res.ok && registrationAllowed) {
        const created = await api.register(DEMO_USERNAME, DEMO_PASSWORD);
        if (created.ok) {
          res = created;
        } else {
          res = await api.login(DEMO_USERNAME, DEMO_PASSWORD);
        }
      }
      setIsLoading(false);
      if (!res.ok) {
        setErrorMsg(res.message || 'Demo access failed.');
        return;
      }
      if (res.token) setSessionToken(res.token);
      onLoginSuccess(res.username || DEMO_USERNAME);
    } catch (err) {
      setIsLoading(false);
      setErrorMsg(`Backend unavailable: ${err instanceof Error ? err.message : String(err)}`);
    }
  };

  return (
    <div
      id="logging-page"
      className="relative min-h-dvh w-full overflow-hidden bg-slate-950 text-slate-100 flex flex-col items-center select-none font-sans"
    >
      {/* The assembly artwork: the crowd reaches inward to the dark centre
          where the ballot card sits. Keep the masthead ("TALOS") above the
          card by anchoring the crop near the top and starting the card below
          the title band. */}
      <div
        aria-hidden="true"
        className="ballot-hero pointer-events-none absolute inset-0"
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_at_center,transparent_30%,rgba(2,6,23,0.42)_100%)]"
      />

      <div className="relative z-10 flex min-h-dvh w-full flex-col items-center px-4 pb-[max(2rem,env(safe-area-inset-bottom))] pt-[max(9rem,24dvh)]">
        <div className="w-full max-w-[420px]">
          {/* Ballot card. Not clipped: the punched notches straddle the edge. */}
          <div className="relative rounded-[20px] border border-slate-600/40 bg-[rgba(16,20,30,0.85)] shadow-[0_30px_90px_-25px_rgba(0,0,0,0.9),0_0_0_1px_rgba(148,163,184,0.06)] backdrop-blur-[8px]">

            {/* Ballot masthead. The artwork already carries the TALOS wordmark,
                so the card introduces only the document, not the product. */}
            <div className="px-6 pb-4 pt-6 text-center sm:px-8">
              <div className="mx-auto mb-3 flex h-12 w-12 items-center justify-center rounded-full border border-sky-400/25 bg-sky-500/10 text-sky-300 shadow-[0_0_30px_rgba(56,189,248,0.18)]">
                <Vote className="h-5 w-5" />
              </div>
              <p className="font-serif text-[11px] font-semibold uppercase tracking-[0.36em] text-sky-200/90">
                Official Ballot
              </p>
              <p className="mt-1 text-[10px] font-mono uppercase tracking-[0.18em] text-slate-500">
                Deliberative assembly · Session access
              </p>
            </div>

            <Perforation />

            <div className="px-6 pb-5 pt-4 sm:px-8">
              {STATIC_DEMO && (
                <div
                  id="static-preview-notice"
                  role="status"
                  className="mb-4 flex items-start gap-2 rounded-lg border border-sky-800/70 bg-sky-950/50 px-3 py-2 text-[11px] leading-relaxed text-sky-200"
                >
                  <span className="mt-1 h-1.5 w-1.5 shrink-0 rounded-full bg-sky-400" />
                  <span>
                    Static preview — no backend is connected. Any credentials
                    open the read-only demo; live experiments need the Talos
                    server.
                  </span>
                </div>
              )}
              {/* Ballot question 01: how this voter signs the roll. */}
              <div className="mb-4">
                <div className="mb-1.5 flex items-baseline justify-between">
                  <span className="text-[9px] font-mono uppercase tracking-[0.22em] text-slate-500">
                    Question 01 · Session type
                  </span>
                  <span className="text-[9px] font-mono text-slate-600">Select one</span>
                </div>
                <div className={`grid gap-2 ${registrationAllowed ? 'grid-cols-2' : 'grid-cols-1'}`}>
                  <button
                    type="button"
                    id="tab-login"
                    aria-pressed={mode === 'login'}
                    onClick={() => {
                      setMode('login');
                      setErrorMsg('');
                    }}
                    className={`flex items-center justify-center gap-2 rounded-lg border px-2.5 py-2 text-[11px] font-semibold transition-all duration-300 cursor-pointer ${
                      mode === 'login'
                        ? 'border-sky-400/60 bg-sky-500/10 text-sky-100 shadow-[0_0_18px_rgba(56,189,248,0.16)]'
                        : 'border-slate-700/70 bg-slate-950/40 text-slate-400 hover:border-slate-500/80 hover:text-slate-200'
                    }`}
                  >
                    <span
                      className={`h-2.5 w-2.5 rounded-full border transition-colors duration-300 ${
                        mode === 'login'
                          ? 'border-sky-200 bg-sky-400 shadow-[0_0_10px_rgba(56,189,248,0.8)]'
                          : 'border-slate-600'
                      }`}
                    />
                    <span>Log In</span>
                  </button>
                  {registrationAllowed && (
                    <button
                      type="button"
                      id="tab-register"
                      aria-pressed={mode === 'register'}
                      onClick={() => {
                        setMode('register');
                        setErrorMsg('');
                      }}
                      className={`flex items-center justify-center gap-2 rounded-lg border px-2.5 py-2 text-[11px] font-semibold transition-all duration-300 cursor-pointer ${
                        mode === 'register'
                          ? 'border-sky-400/60 bg-sky-500/10 text-sky-100 shadow-[0_0_18px_rgba(56,189,248,0.16)]'
                          : 'border-slate-700/70 bg-slate-950/40 text-slate-400 hover:border-slate-500/80 hover:text-slate-200'
                      }`}
                    >
                      <span
                        className={`h-2.5 w-2.5 rounded-full border transition-colors duration-300 ${
                          mode === 'register'
                            ? 'border-sky-200 bg-sky-400 shadow-[0_0_10px_rgba(56,189,248,0.8)]'
                            : 'border-slate-600'
                        }`}
                      />
                      <span>Register</span>
                    </button>
                  )}
                </div>
              </div>

              {/* Error Notification */}
              {errorMsg && (
                <div
                  role="alert"
                  className="mb-4 flex items-center gap-2 rounded-lg border border-red-800/80 bg-red-950/60 px-3 py-2 text-xs text-red-300"
                >
                  <span className="h-1.5 w-1.5 rounded-full bg-red-400" />
                  <span>{errorMsg}</span>
                </div>
              )}

              {/* Write-in lines */}
              <form onSubmit={handleSubmit} className="space-y-3.5">
                <div>
                  <label htmlFor="input-username" className={FIELD_LABEL}>
                    <span className="text-sky-400/80">01</span>
                    <span>Identity</span>
                  </label>
                  <div className="relative">
                    <div className="pointer-events-none absolute inset-y-0 left-0 flex items-center pl-3 text-slate-500">
                      <User className="h-4 w-4" />
                    </div>
                    <input
                      id="input-username"
                      type="text"
                      required
                      value={username}
                      onChange={(e) => setUsername(e.target.value)}
                      placeholder="e.g. Panos"
                      autoComplete="username"
                      autoCapitalize="none"
                      spellCheck={false}
                      className={FIELD_INPUT}
                    />
                  </div>
                </div>

                {mode === 'register' && (
                  <div>
                    <label htmlFor="input-email" className={FIELD_LABEL}>
                      <span className="text-sky-400/80">02</span>
                      <span>Email Address</span>
                    </label>
                    <div className="relative">
                      <div className="pointer-events-none absolute inset-y-0 left-0 flex items-center pl-3 text-slate-500">
                        <Mail className="h-4 w-4" />
                      </div>
                      <input
                        id="input-email"
                        type="email"
                        required
                        value={email}
                        onChange={(e) => setEmail(e.target.value)}
                        placeholder="analyst@domain.org"
                        autoComplete="email"
                        inputMode="email"
                        className={FIELD_INPUT}
                      />
                    </div>
                  </div>
                )}

                <div>
                  <div className="mb-1.5 flex items-center justify-between">
                    <label htmlFor="input-password" className={`${FIELD_LABEL} mb-0`}>
                      <span className="text-sky-400/80">
                        {mode === 'register' ? '03' : '02'}
                      </span>
                      <span>Secret ballot</span>
                    </label>
                    <button
                      type="button"
                      onClick={() => setShowPassword(prev => !prev)}
                      className="flex items-center gap-1 text-[10px] font-mono uppercase tracking-[0.12em] text-slate-400 transition-colors hover:text-sky-300 cursor-pointer"
                    >
                      {showPassword ? <EyeOff className="h-3 w-3" /> : <Eye className="h-3 w-3" />}
                      <span>{showPassword ? 'Hide' : 'Show'}</span>
                    </button>
                  </div>
                  <div className="relative">
                    <div className="pointer-events-none absolute inset-y-0 left-0 flex items-center pl-3 text-slate-500">
                      <Lock className="h-4 w-4" />
                    </div>
                    <input
                      id="input-password"
                      type={showPassword ? 'text' : 'password'}
                      required
                      value={password}
                      onChange={(e) => setPassword(e.target.value)}
                      placeholder="••••••••••••"
                      autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
                      className={FIELD_INPUT}
                    />
                  </div>
                </div>

                {mode === 'register' && (
                  <div>
                    <label htmlFor="input-confirm-password" className={FIELD_LABEL}>
                      <span className="text-sky-400/80">04</span>
                      <span>Confirm ballot</span>
                    </label>
                    <div className="relative">
                      <div className="pointer-events-none absolute inset-y-0 left-0 flex items-center pl-3 text-slate-500">
                        <Lock className="h-4 w-4" />
                      </div>
                      <input
                        id="input-confirm-password"
                        type={showPassword ? 'text' : 'password'}
                        required
                        value={confirmPassword}
                        onChange={(e) => setConfirmPassword(e.target.value)}
                        placeholder="••••••••••••"
                        autoComplete="new-password"
                        className={FIELD_INPUT}
                      />
                    </div>
                  </div>
                )}

                {/* Cast the ballot. The glow is the card answering the hands. */}
                <button
                  id="btn-auth-submit"
                  type="submit"
                  disabled={isLoading}
                  className="group mt-1 flex w-full items-center justify-center gap-2 rounded-xl bg-blue-600 px-4 py-2.5 text-xs font-semibold tracking-wide text-white shadow-[0_10px_30px_-10px_rgba(37,99,235,0.85)] transition-all duration-300 hover:bg-blue-500 hover:shadow-[0_0_26px_rgba(59,130,246,0.45)] focus-visible:outline-none focus-visible:shadow-[0_0_28px_rgba(59,130,246,0.55)] focus-visible:ring-2 focus-visible:ring-sky-300/80 disabled:cursor-wait disabled:opacity-60 cursor-pointer"
                >
                  {isLoading ? (
                    <>
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      <span>Casting ballot…</span>
                    </>
                  ) : (
                    <>
                      <Vote className="h-3.5 w-3.5" />
                      <span>{mode === 'login' ? 'Cast ballot' : 'Register & cast ballot'}</span>
                      <ArrowRight className="h-3.5 w-3.5 transition-transform duration-300 group-hover:translate-x-0.5" />
                    </>
                  )}
                </button>
              </form>
            </div>

            <Perforation />

            {/* The stub keeps the demo shortcut and the enclave note. */}
            <div className="px-6 pb-5 pt-3 sm:px-8">
              <div className="flex items-center justify-between text-[9px] font-mono uppercase tracking-[0.18em] text-slate-600">
                <span>Ballot stub</span>
                <span className="inline-flex items-center gap-1">
                  <Shield className="h-3 w-3" />
                  Secure local enclave
                </span>
              </div>
              <div className="mt-3 flex flex-col items-center gap-2">
                <button
                  type="button"
                  onClick={handleQuickDemo}
                  disabled={isLoading}
                  className="flex items-center gap-1.5 text-[11px] font-mono text-slate-300 transition-colors hover:text-sky-300 disabled:opacity-60 cursor-pointer"
                >
                  <Sparkles className="h-3 w-3 text-amber-400" />
                  <span>
                    Quick Demo: Connect as{' '}
                    <strong className="text-white">{DEMO_USERNAME}</strong>
                  </span>
                </button>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
