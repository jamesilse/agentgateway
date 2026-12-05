//! Import external gateway configuration into standalone agentgateway configuration.
//!
//! Importers normalize source-specific configuration into [`ImportPlan`]. The shared
//! emitter then produces and validates agentgateway configuration, keeping source
//! adapters independent from the target configuration format.

use std::collections::{HashMap, HashSet};

use anyhow::{Context, bail};
use indexmap::IndexMap;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

/// LiteLLM's `ROUTER_MAX_FALLBACKS`, the recursion depth cap for fallback attempts.
const DEFAULT_MAX_FALLBACKS: usize = 5;

/// A source-specific configuration adapter.
pub trait ConfigImporter: Send + Sync {
	fn source(&self) -> &'static str;
	fn import(&self, input: &str) -> anyhow::Result<ImportPlan>;
}

/// Source-neutral representation consumed by the agentgateway configuration emitter.
#[derive(Debug, Default)]
pub struct ImportPlan {
	pub providers: Vec<ImportedProvider>,
	pub models: Vec<ImportedModel>,
	pub routes: IndexMap<String, ImportedRoute>,
	pub aliases: IndexMap<String, String>,
	pub findings: Vec<ImportFinding>,
	/// Outlier-detection policy applied to emitted model backends that do not override it. Populated from
	/// source-wide health settings (for example LiteLLM `router_settings.cooldown_time`).
	pub model_health: Option<Value>,
}

#[derive(Debug)]
pub struct ImportedProvider {
	pub name: String,
	pub provider: String,
	pub params: Map<String, Value>,
	pub request_headers: IndexMap<String, String>,
	/// Backend authentication emitted as the provider's `defaults.auth`.
	pub auth: Option<Value>,
}

#[derive(Debug)]
pub enum ImportedModelProvider {
	Inline(String),
	Reference(String),
}

#[derive(Debug)]
pub struct ImportedModel {
	/// Stable identity of the source deployment, emitted as the model `id`.
	pub id: Option<String>,
	pub name: String,
	pub provider: ImportedModelProvider,
	pub params: Map<String, Value>,
	pub defaults: Map<String, Value>,
	pub request_headers: IndexMap<String, String>,
	pub request_headers_override_defaults: bool,
	/// Backend authentication emitted as the model's `auth`. When unset, the provider default applies.
	pub auth: Option<Value>,
	pub weight: usize,
	/// False when the deployment overrides source-wide health settings, so
	/// [`ImportPlan::model_health`] is not applied to it.
	pub inherits_model_health: bool,
}

#[derive(Debug, Default)]
pub struct ImportedRoute {
	pub targets: Vec<String>,
	pub fallback_groups: Vec<Vec<String>>,
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum ImportStatus {
	Exact,
	Approximate,
	Manual,
	Unsupported,
}

impl ImportStatus {
	pub fn as_str(self) -> &'static str {
		match self {
			Self::Exact => "exact",
			Self::Approximate => "approximate",
			Self::Manual => "manual",
			Self::Unsupported => "unsupported",
		}
	}
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct ImportFinding {
	pub source_path: String,
	pub status: ImportStatus,
	pub message: String,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ImportResult {
	pub source: String,
	pub config: Value,
	pub findings: Vec<ImportFinding>,
}

#[derive(Debug, Clone)]
pub struct ImportOptions {
	pub database_url: String,
}

impl Default for ImportOptions {
	fn default() -> Self {
		Self {
			database_url: "sqlite://data.db".to_string(),
		}
	}
}

pub fn available_sources() -> Vec<&'static str> {
	importers()
		.iter()
		.map(|importer| importer.source())
		.collect()
}

pub fn import_config(source: &str, input: &str) -> anyhow::Result<ImportResult> {
	import_config_with_options(source, input, &ImportOptions::default())
}

pub fn import_config_with_options(
	source: &str,
	input: &str,
	options: &ImportOptions,
) -> anyhow::Result<ImportResult> {
	let importer = importers()
		.into_iter()
		.find(|importer| importer.source().eq_ignore_ascii_case(source))
		.ok_or_else(|| {
			anyhow::anyhow!(
				"unsupported import source {source:?}; supported sources: {}",
				available_sources().join(", ")
			)
		})?;
	let plan = importer.import(input)?;
	emit(importer.source(), plan, options)
}

fn importers() -> Vec<Box<dyn ConfigImporter>> {
	vec![Box::new(LiteLlmImporter)]
}

fn emit(source: &str, plan: ImportPlan, options: &ImportOptions) -> anyhow::Result<ImportResult> {
	let ImportPlan {
		providers,
		models,
		routes,
		aliases,
		findings,
		model_health,
	} = plan;
	let model_by_name: HashMap<_, _> = models
		.iter()
		.map(|model| (model.name.as_str(), model))
		.collect();
	let internal_names = models
		.iter()
		.map(|model| model.name.as_str())
		.collect::<HashSet<_>>();
	let direct_model_names = routes
		.iter()
		.filter_map(|(public_name, route)| {
			let [target] = route.targets.as_slice() else {
				return None;
			};
			if !route.fallback_groups.is_empty()
				|| (internal_names.contains(public_name.as_str()) && public_name != target)
			{
				return None;
			}
			Some((target.clone(), public_name.clone()))
		})
		.collect::<HashMap<_, _>>();
	let emitted_models = models
		.iter()
		.map(|model| {
			let direct_name = direct_model_names.get(&model.name);
			let mut value = Map::new();
			if let Some(id) = &model.id {
				value.insert("id".to_string(), json!(id));
			}
			value.insert(
				"name".to_string(),
				json!(direct_name.unwrap_or(&model.name)),
			);
			if direct_name.is_none() {
				value.insert("visibility".to_string(), json!("internal"));
			}
			let provider = match &model.provider {
				ImportedModelProvider::Inline(provider) => json!(provider),
				ImportedModelProvider::Reference(reference) => {
					json!({"reference": reference})
				},
			};
			value.insert("provider".to_string(), provider);
			value.insert("params".to_string(), Value::Object(model.params.clone()));
			if !model.defaults.is_empty() {
				value.insert(
					"defaults".to_string(),
					Value::Object(model.defaults.clone()),
				);
			}
			if model.request_headers_override_defaults || !model.request_headers.is_empty() {
				value.insert(
					"requestHeaders".to_string(),
					json!({"set": model.request_headers}),
				);
			}
			if let Some(auth) = &model.auth {
				value.insert("auth".to_string(), auth.clone());
			}
			if model.inherits_model_health
				&& let Some(health) = &model_health
			{
				value.insert("health".to_string(), health.clone());
			}
			Value::Object(value)
		})
		.collect::<Vec<_>>();

	let mut virtual_models = Vec::new();
	for (name, route) in &routes {
		if route.targets.is_empty() {
			continue;
		}
		if let [target] = route.targets.as_slice()
			&& direct_model_names.get(target) == Some(name)
		{
			continue;
		}
		let routing = route_routing(route, &model_by_name, &direct_model_names);
		virtual_models.push(json!({"name": name, "routing": routing}));
	}
	for (alias, target) in aliases {
		let Some(route) = routes.get(&target) else {
			continue;
		};
		if route.targets.is_empty() {
			continue;
		}
		let routing = route_routing(route, &model_by_name, &direct_model_names);
		virtual_models.push(json!({"name": alias, "routing": routing}));
	}

	let mut config = crate::types::local::default_standalone_config(&options.database_url);
	let mut llm = Map::from_iter([
		("gateways".to_string(), json!("default")),
		("models".to_string(), Value::Array(emitted_models)),
	]);
	if !providers.is_empty() {
		let providers = providers
			.into_iter()
			.map(|provider| {
				let mut value = Map::from_iter([
					("name".to_string(), json!(provider.name)),
					("provider".to_string(), json!(provider.provider)),
					("params".to_string(), Value::Object(provider.params)),
				]);
				if !provider.request_headers.is_empty() {
					value.insert(
						"defaults".to_string(),
						json!({
							"requestHeaders": {"set": provider.request_headers}
						}),
					);
				}
				if let Some(auth) = provider.auth {
					value.entry("defaults").or_insert_with(|| json!({}))["auth"] = auth;
				}
				Value::Object(value)
			})
			.collect();
		llm.insert("providers".to_string(), Value::Array(providers));
	}
	if !virtual_models.is_empty() {
		llm.insert("virtualModels".to_string(), Value::Array(virtual_models));
	}
	config
		.as_object_mut()
		.expect("default standalone config must be an object")
		.insert("llm".to_string(), Value::Object(llm));
	let yaml = crate::yaml::to_string(&config)?;
	let _: crate::types::local::LocalConfig =
		crate::yaml::from_str(&yaml).context("generated agentgateway configuration is invalid")?;
	Ok(ImportResult {
		source: source.to_string(),
		config,
		findings,
	})
}

fn route_routing(
	route: &ImportedRoute,
	model_by_name: &HashMap<&str, &ImportedModel>,
	direct_model_names: &HashMap<String, String>,
) -> Value {
	if route.fallback_groups.is_empty() {
		let targets = route
			.targets
			.iter()
			.map(|target| {
				let weight = model_by_name.get(target.as_str()).map_or(1, |m| m.weight);
				let target = direct_model_names.get(target).unwrap_or(target);
				json!({"model": target, "weight": weight})
			})
			.collect::<Vec<_>>();
		json!({"weighted": {"targets": targets}})
	} else {
		let mut targets = route
			.targets
			.iter()
			.map(|target| {
				let target = direct_model_names.get(target).unwrap_or(target);
				json!({"model": target, "priority": 0})
			})
			.collect::<Vec<_>>();
		for (priority, fallback_group) in route.fallback_groups.iter().enumerate() {
			for fallback in fallback_group {
				let fallback = direct_model_names.get(fallback).unwrap_or(fallback);
				targets.push(json!({"model": fallback, "priority": priority + 1}));
			}
		}
		json!({"failover": {"targets": targets}})
	}
}

struct LiteLlmImporter;

#[derive(Debug, Deserialize)]
struct LiteLlmConfig {
	#[serde(default)]
	model_list: Vec<LiteLlmModel>,
	#[serde(default)]
	credential_list: Vec<Value>,
	#[serde(default)]
	router_settings: Map<String, Value>,
	#[serde(default)]
	litellm_settings: Map<String, Value>,
	#[serde(default)]
	general_settings: Map<String, Value>,
	#[serde(default)]
	environment_variables: Map<String, Value>,
	#[serde(flatten)]
	other: Map<String, Value>,
}

#[derive(Debug, Deserialize)]
struct LiteLlmModel {
	model_name: String,
	#[serde(default)]
	litellm_params: Map<String, Value>,
	#[serde(default)]
	model_info: Map<String, Value>,
	#[serde(flatten)]
	other: Map<String, Value>,
}

#[derive(Debug)]
struct LiteLlmCredential {
	name: String,
	source_path: String,
	provider_hint: Option<String>,
	params: Map<String, Value>,
	base_key: &'static str,
	azure_auth: Map<String, Value>,
	upstream_headers: LiteLlmUpstreamHeaders,
}

#[derive(Debug, Default)]
struct LiteLlmUpstreamHeaders {
	organization: LiteLlmOrganization,
	extra_headers: LiteLlmExtraHeaders,
}

impl LiteLlmUpstreamHeaders {
	fn any_present(&self) -> bool {
		self.organization.present || self.extra_headers.present
	}
}

#[derive(Debug, Default)]
struct LiteLlmOrganization {
	present: bool,
	value: Option<String>,
}

#[derive(Debug, Default)]
struct LiteLlmExtraHeaders {
	present: bool,
	values: IndexMap<String, String>,
	exact_findings: Vec<ImportFinding>,
}

#[derive(Debug)]
struct LiteLlmCredentials {
	entries: IndexMap<String, LiteLlmCredential>,
	ambiguous: HashSet<String>,
	used: HashSet<String>,
	emitted: HashMap<(String, String), String>,
	reported_request_headers: HashSet<String>,
	reported_organization_providers: HashSet<(String, String)>,
}

impl ConfigImporter for LiteLlmImporter {
	fn source(&self) -> &'static str {
		"litellm"
	}

	fn import(&self, input: &str) -> anyhow::Result<ImportPlan> {
		let mut config: LiteLlmConfig =
			crate::yaml::from_str(input).context("invalid LiteLLM configuration")?;
		if config.model_list.is_empty() {
			bail!("LiteLLM configuration does not contain any model_list entries");
		}

		let mut plan = ImportPlan::default();
		let aws_credentials = config
			.credential_list
			.iter()
			.filter(|entry| {
				// A shared STS endpoint does not change the identity; LiteLLM treats null as unset.
				LITELLM_AWS_AUTH_PARAMS.iter().any(|(key, _)| {
					*key != "aws_sts_endpoint"
						&& entry
							.pointer(&format!("/credential_values/{key}"))
							.is_some_and(|value| !value.is_null())
				})
			})
			.filter_map(|entry| Some(entry.get("credential_name")?.as_str()?.to_string()))
			.collect::<HashSet<_>>();
		// LiteLLM falls back to these variables for every Bedrock deployment that leaves the parameter unset.
		let aws_environment = LITELLM_AWS_AUTH_PARAMS[3..]
			.iter()
			.map(|(key, _)| key.to_ascii_uppercase())
			.chain(["AWS_BEARER_TOKEN_BEDROCK".to_string()])
			.any(|key| {
				config
					.environment_variables
					.get(&key)
					.is_some_and(|value| !value.is_null())
			});
		let secret_manager = litellm_secret_manager(&config.general_settings);
		for (index, credential) in config.credential_list.iter_mut().enumerate() {
			if let Some(Value::Object(values)) = credential.get_mut("credential_values") {
				review_litellm_secret_references(
					values,
					&format!("credential_list[{index}].credential_values"),
					secret_manager.as_ref(),
					&mut plan.findings,
				);
			}
		}
		let mut credentials = LiteLlmCredentials::parse(config.credential_list, &mut plan.findings);
		let use_rpm_weights = match config.router_settings.get("routing_strategy") {
			None => true,
			Some(Value::String(strategy)) => strategy == "simple-shuffle",
			Some(_) => false,
		};
		let mut deployments = Vec::new();
		// A literal value in the file replaces the process environment, so only that one is known here.
		let environment = config
			.environment_variables
			.get("LITELLM_ENVIRONMENT")
			.filter(|environment| {
				!matches!(environment, Value::String(reference) if reference.starts_with("os.environ/"))
			});
		let global_openai_key = ["api_key", "openai_key"].into_iter().find(|key| {
			config
				.litellm_settings
				.get(*key)
				.is_some_and(|v| !v.is_null() && v.as_str() != Some(""))
		});
		let router_defaults = litellm_router_defaults(
			config.router_settings.get("default_litellm_params"),
			&mut plan.findings,
		);
		let mut counts = HashMap::<String, usize>::new();
		for (index, mut model) in config.model_list.into_iter().enumerate() {
			let source_path = format!("model_list[{index}]");
			review_litellm_secret_references(
				&mut model.litellm_params,
				&format!("{source_path}.litellm_params"),
				secret_manager.as_ref(),
				&mut plan.findings,
			);
			let model_id = model
				.litellm_params
				.get("model")
				.and_then(Value::as_str)
				.unwrap_or_default()
				.to_string();
			let mut base_key = azure_base_key(&model.litellm_params);
			let credential = model
				.litellm_params
				.get("litellm_credential_name")
				.and_then(Value::as_str)
				.and_then(|name| credentials.entries.get(name));
			let key_credential = credential.filter(|credential| credential.params.contains_key("apiKey"));
			let key_path = match key_credential {
				Some(credential) if !model.litellm_params.contains_key("api_key") => {
					format!("{}.credential_values", credential.source_path)
				},
				_ => format!("{source_path}.litellm_params"),
			};
			let deployment = counts.entry(model.model_name.clone()).or_default();
			*deployment += 1;
			let internal_name = imported_model_name(self.source(), &model.model_name, *deployment);
			let model_findings = plan.findings.len();
			let id = model.model_info.get("id").and_then(litellm_model_id);
			let id_finding = plan.findings.len();
			let Some((public_name, mut imported, credential_name, model_upstream_headers)) =
				import_litellm_model(
					internal_name.clone(),
					model,
					&source_path,
					use_rpm_weights,
					credential,
					environment,
					&aws_credentials,
					aws_environment,
					&router_defaults,
					&mut plan.findings,
				)
			else {
				if id.is_some() {
					plan.findings.insert(
						id_finding,
						ImportFinding {
							source_path: format!("{source_path}.model_info.id"),
							status: ImportStatus::Manual,
							message:
								"LiteLLM deployment id was not emitted because its deployment was not emitted"
									.to_string(),
						},
					);
				}
				continue;
			};
			let mut endpoint_path = format!("{source_path}.litellm_params");
			let credential = credential_name
				.as_ref()
				.and_then(|name| credentials.entries.get(name));
			if let Some(credential) = credential
				&& !imported.params.contains_key("baseUrl")
				&& credential.params.contains_key("baseUrl")
			{
				endpoint_path = format!("{}.credential_values", credential.source_path);
				base_key = credential.base_key;
			}
			if matches!(&imported.provider, ImportedModelProvider::Inline(provider) if provider == "azure")
			{
				// Checked against the credential's own values, before it is applied, so a deployment
				// cannot pass on another deployment's mapping or leave an unused provider behind.
				let mut params = credential.map_or_else(Map::new, |credential| credential.params.clone());
				params.extend(imported.params.clone());
				params.remove("model");
				let shared = credential
					.filter(|credential| credential.params == params)
					.and_then(|credential| {
						let key = (credential.name.clone(), "azure".to_string());
						credentials.emitted.get(&key)
					})
					.and_then(|name| {
						plan
							.providers
							.iter()
							.find(|provider| &provider.name == name)
					});
				// LiteLLM reads a credential's base_url in preference to the model's api_base.
				let shadowed = base_key == "api_base"
					&& imported.params.contains_key("baseUrl")
					&& credential.is_some_and(|credential| {
						credential.base_key == "base_url" && credential.params.contains_key("baseUrl")
					});
				let mapped = map_azure_endpoint(
					&mut params,
					&model_id,
					&endpoint_path,
					base_key,
					&mut Vec::new(),
				);
				// A provider already emitted for the credential has had its key moved to backend auth.
				map_azure_api_key(&mut params, &mut None, &key_path, &mut Vec::new());
				if shadowed || !mapped || shared.is_some_and(|provider| provider.params != params) {
					plan
						.findings
						.retain(|finding| finding.source_path != source_path);
					// A credential without provider values emits no provider, so its reference is still reported.
					if let Some(credential_name) = credential_name.as_ref().filter(|_| {
						credential.is_some_and(|credential| {
							credential.params.is_empty() && !credential.upstream_headers.any_present()
						})
					}) {
						credentials.apply(
							self.source(),
							&source_path,
							credential_name,
							&model_upstream_headers,
							&mut imported,
							&mut plan,
						);
					}
					let params_path = format!("{source_path}.litellm_params.");
					for finding in &mut plan.findings[model_findings..] {
						if finding.status == ImportStatus::Exact
							&& (finding.source_path.starts_with(&params_path)
								|| finding.message == LITELLM_AZURE_AUTH_MAPPED)
						{
							finding.status = ImportStatus::Manual;
							finding.message.push_str(", but the model was not emitted");
						}
					}
					plan.findings.push(ImportFinding {
						source_path: format!("{endpoint_path}.{base_key}"),
						status: ImportStatus::Manual,
						message: format!(
							"LiteLLM endpoint for {model_id:?} cannot be derived from {base_key} as an agentgateway Azure resource; the model was not emitted"
						),
					});
					continue;
				}
			}
			imported.id = id;
			// LiteLLM ignores api_version on OpenAI endpoints, so it must not count as a credential override.
			let ignored_api_version = matches!(&imported.provider, ImportedModelProvider::Inline(provider) if provider == "openAI")
				&& imported.params.remove("azureApiVersion").is_some();
			if let Some(credential_name) = credential_name {
				credentials.apply(
					self.source(),
					&source_path,
					&credential_name,
					&model_upstream_headers,
					&mut imported,
					&mut plan,
				);
			}
			let mut azure = match &imported.provider {
				ImportedModelProvider::Inline(provider) => {
					(provider == "azure").then_some((&mut imported.params, &mut imported.auth))
				},
				ImportedModelProvider::Reference(reference) => plan
					.providers
					.iter_mut()
					.find(|provider| &provider.name == reference && provider.provider == "azure")
					.map(|provider| (&mut provider.params, &mut provider.auth)),
			};
			if let Some((params, _)) = &mut azure
				&& !params.contains_key("azureResourceName")
			{
				map_azure_endpoint(
					params,
					&model_id,
					&endpoint_path,
					base_key,
					&mut plan.findings,
				);
			}
			if let Some((params, auth)) = azure {
				map_azure_api_key(params, auth, &key_path, &mut plan.findings);
			}
			apply_litellm_endpoint_params(
				&source_path,
				global_openai_key,
				ignored_api_version,
				&mut imported,
				&mut plan,
			);
			deployments.push((id_finding, source_path, public_name.clone()));
			plan
				.routes
				.entry(public_name)
				.or_default()
				.targets
				.push(internal_name);
			plan.models.push(imported);
		}
		// agentgateway keys a model by its id, else its name, and a backend by `<id>` or `<name>:<index>`.
		let conflicts = plan
			.models
			.iter()
			.enumerate()
			.map(|(index, model)| {
				model.id.as_ref().is_some_and(|id| {
					let name = id
						.rsplit_once(':')
						.filter(|(_, index)| index.parse::<usize>().is_ok())
						.map_or(id.as_str(), |(name, _)| name);
					plan.models.iter().zip(&deployments).enumerate().any(
						|(other, (other_model, (_, _, public_name)))| {
							other != index
								&& (other_model.id.as_ref() == Some(id)
									|| [other_model.name.as_str(), public_name.as_str()]
										.iter()
										.any(|other_name| *other_name == id || *other_name == name))
						},
					)
				})
			})
			.collect::<Vec<_>>();
		for ((model, conflict), (id_finding, source_path, _)) in
			plan.models.iter_mut().zip(conflicts).zip(deployments).rev()
		{
			let Some(id) = &model.id else {
				continue;
			};
			let (status, message) = if conflict {
				(
					ImportStatus::Manual,
					format!(
						"LiteLLM deployment id {id:?} conflicts with the id or name of another imported model and was not emitted"
					),
				)
			} else {
				(
					ImportStatus::Approximate,
					"LiteLLM deployment id maps to the agentgateway model id; requests addressed to the deployment id and the x-litellm-model-id response header are not preserved"
						.to_string(),
				)
			};
			if conflict {
				model.id = None;
			}
			plan.findings.insert(
				id_finding,
				ImportFinding {
					source_path: format!("{source_path}.model_info.id"),
					status,
					message,
				},
			);
		}
		credentials.report_unused(&mut plan.findings);

		let fallbacks = config
			.router_settings
			.get("fallbacks")
			.map(|fallbacks| ("router_settings.fallbacks", fallbacks))
			.or_else(|| {
				config
					.litellm_settings
					.get("fallbacks")
					.map(|fallbacks| ("litellm_settings.fallbacks", fallbacks))
			});
		if let Some((source_path, fallbacks)) = fallbacks {
			apply_fallbacks(fallbacks, source_path, &mut plan);
		}
		if let Some(aliases) = config.router_settings.get("model_group_alias") {
			apply_model_group_aliases(aliases, &mut plan);
		}

		let router_default_fallbacks = config.router_settings.get("default_fallbacks");
		let litellm_default_fallbacks = config.litellm_settings.get("default_fallbacks");
		if router_default_fallbacks.is_some() && litellm_default_fallbacks.is_some() {
			plan.findings.push(ImportFinding {
				source_path: "litellm_settings.default_fallbacks".to_string(),
				status: ImportStatus::Manual,
				message:
					"litellm_settings.default_fallbacks is shadowed by router_settings.default_fallbacks; the router_settings value was applied"
						.to_string(),
			});
		}
		let default_fallbacks = router_default_fallbacks
			.map(|default_fallbacks| ("router_settings.default_fallbacks", default_fallbacks))
			.or_else(|| {
				litellm_default_fallbacks
					.map(|default_fallbacks| ("litellm_settings.default_fallbacks", default_fallbacks))
			});
		let max_fallbacks = config
			.router_settings
			.get("max_fallbacks")
			.and_then(Value::as_u64)
			.map(|max_fallbacks| max_fallbacks as usize)
			.unwrap_or(DEFAULT_MAX_FALLBACKS);
		let mut removed_fallback_targets = false;
		if max_fallbacks == 0 {
			// LiteLLM raises before attempting any fallback group, so no failover survives, not even
			// the explicitly configured groups applied above.
			for route in plan.routes.values_mut() {
				if !route.fallback_groups.is_empty() {
					route.fallback_groups = Vec::new();
					removed_fallback_targets = true;
				}
			}
		}
		if let Some((source_path, default_fallbacks)) = default_fallbacks {
			apply_default_fallbacks(
				default_fallbacks,
				source_path,
				fallbacks.map(|(_, fallbacks)| fallbacks),
				max_fallbacks,
				&mut plan,
			);
		}

		if let Some(strategy) = config.router_settings.get("routing_strategy") {
			let (status, message) = match strategy.as_str() {
				Some("simple-shuffle") => (
					ImportStatus::Approximate,
					"Approximated LiteLLM simple-shuffle with generated agentgateway routing; RPM is used only by weighted routes"
						.to_string(),
				),
				Some(strategy) => (
					ImportStatus::Unsupported,
					format!(
						"LiteLLM routing strategy {strategy:?} is not preserved; generated routes use equal weights or priority failover"
					),
				),
				None => (
					ImportStatus::Manual,
					"Routing strategy must be a string and was not preserved".to_string(),
				),
			};
			plan.findings.push(ImportFinding {
				source_path: "router_settings.routing_strategy".to_string(),
				status,
				message,
			});
		}
		apply_litellm_health(&config.router_settings, &mut plan);
		for (setting, value) in &config.router_settings {
			let source_path = format!("router_settings.{setting}");
			if setting == "cache_responses" {
				report_litellm_response_cache(&mut plan.findings, &source_path, value);
				continue;
			}
			let cache_message = match setting.as_str() {
				"redis_url" | "redis_host" | "redis_port" | "redis_password" | "redis_db"
				| "cache_kwargs" => Some(
					"LiteLLM router Redis coordination settings were not emitted; review shared routing, cooldown, and usage state separately from response caching. These settings can also configure the backend when router response caching is enabled",
				),
				"caching_groups" => Some(
					"LiteLLM response-cache sharing across model groups was not preserved; review cache-key isolation when configuring response caching manually",
				),
				_ => None,
			};
			if let Some(message) = cache_message {
				report_litellm_cache_value(
					&mut plan.findings,
					&source_path,
					value,
					ImportStatus::Manual,
					message,
				);
				continue;
			}
			match setting.as_str() {
				"fallbacks"
				| "routing_strategy"
				| "model_group_alias"
				| "default_fallbacks"
				| "default_litellm_params"
				| "allowed_fails"
				| "allowed_fails_policy"
				| "cooldown_time"
				| "disable_cooldowns" => continue,
				"max_fallbacks" => {
					let (status, message) = match config.router_settings.get(setting).and_then(Value::as_u64)
					{
						None => (
							ImportStatus::Manual,
							"max_fallbacks must be a non-negative integer; the LiteLLM default of 5 was assumed"
								.to_string(),
						),
						Some(0) if removed_fallback_targets => (
							ImportStatus::Exact,
							"max_fallbacks: 0 disables LiteLLM fallbacks; emitted failover targets were removed"
								.to_string(),
						),
						Some(0) => (
							ImportStatus::Exact,
							"max_fallbacks: 0 disables LiteLLM fallbacks".to_string(),
						),
						Some(_) if default_fallbacks.is_none() => (
							ImportStatus::Manual,
							"No automatic mapping is available; review this router setting".to_string(),
						),
						Some(_) => (
							ImportStatus::Exact,
							"max_fallbacks bounds the flattened failover chain length".to_string(),
						),
					};
					plan.findings.push(ImportFinding {
						source_path: format!("router_settings.{setting}"),
						status,
						message,
					});
				},
				"context_window_fallbacks" | "content_policy_fallbacks" => {
					plan.findings.push(ImportFinding {
						source_path: format!("router_settings.{setting}"),
						status: ImportStatus::Manual,
						message: format!(
							"LiteLLM {setting} is conditional on specific error types and cannot be represented by agentgateway's unconditional priority failover; configure equivalent behavior manually"
						),
					});
				},
				_ => {
					plan.findings.push(ImportFinding {
						source_path: format!("router_settings.{setting}"),
						status: ImportStatus::Manual,
						message: "No automatic mapping is available; review this router setting".to_string(),
					});
				},
			}
		}
		for (section, values) in [
			("general_settings", &config.general_settings),
			("environment_variables", &config.environment_variables),
		] {
			for (setting, value) in values {
				if setting == "database_url"
					|| (section == "environment_variables" && setting == "DATABASE_URL")
				{
					report_litellm_database(&mut plan.findings, &format!("{section}.{setting}"));
					continue;
				}
				if section == "general_settings"
					&& matches!(
						setting.as_str(),
						"key_management_system" | "use_azure_key_vault" | "use_google_kms"
					) {
					plan.findings.push(ImportFinding {
						source_path: format!("{section}.{setting}"),
						status: ImportStatus::Unsupported,
						message: "agentgateway has no secret manager integration; os.environ/ references are emitted as process environment references"
							.to_string(),
					});
					continue;
				}
				if section == "general_settings"
					&& setting == "key_management_settings"
					&& let Some(Value::Object(settings)) = values.get(setting)
					&& !settings.is_empty()
				{
					report_unmapped_fields(
						&mut plan.findings,
						&format!("{section}.{setting}"),
						settings,
						ImportStatus::Unsupported,
						"LiteLLM secret manager setting has no agentgateway equivalent and was not emitted",
					);
					continue;
				}
				if let Some((status, message)) = litellm_observability_guidance(section, setting) {
					let source_path = format!("{section}.{setting}");
					report_litellm_cache_value(&mut plan.findings, &source_path, value, status, message);
					continue;
				}
				if let Some((status, message)) = litellm_operational_guidance(section, setting) {
					plan.findings.push(ImportFinding {
						source_path: format!("{section}.{setting}"),
						status,
						message,
					});
					continue;
				}
				plan.findings.push(ImportFinding {
					source_path: format!("{section}.{setting}"),
					status: ImportStatus::Manual,
					message: "Requires manual review and was not emitted".to_string(),
				});
			}
		}
		for (setting, value) in &config.litellm_settings {
			if matches!(setting.as_str(), "fallbacks" | "default_fallbacks") {
				continue;
			}
			if setting == "cache" {
				report_litellm_response_cache(&mut plan.findings, "litellm_settings.cache", value);
				continue;
			}
			if setting == "cache_params" {
				report_litellm_cache_params(&mut plan.findings, value);
				continue;
			}
			if setting == "database_url" {
				report_litellm_database(&mut plan.findings, &format!("litellm_settings.{setting}"));
				continue;
			}
			if setting == "custom_prompt_dict" {
				report_litellm_cache_value(
					&mut plan.findings,
					"litellm_settings.custom_prompt_dict",
					value,
					ImportStatus::Unsupported,
					PROMPT_TEMPLATE_GUIDANCE,
				);
				continue;
			}
			if setting == "disable_hf_tokenizer_download" {
				plan.findings.push(ImportFinding {
					source_path: format!("litellm_settings.{setting}"),
					status: ImportStatus::Manual,
					message: "LiteLLM tokenizer download setting was not emitted; agentgateway estimates input tokens with a built-in tokenizer and does not download Hugging Face tokenizers. Review anything that depends on LiteLLM token counts".to_string(),
				});
				continue;
			}
			let source_path = format!("litellm_settings.{setting}");
			if matches!(
				setting.as_str(),
				"callbacks" | "success_callback" | "failure_callback" | "service_callback"
			) {
				report_litellm_callbacks(&mut plan.findings, &source_path, value);
				continue;
			}
			if let Some((status, message)) = litellm_observability_guidance("litellm_settings", setting) {
				report_litellm_cache_value(&mut plan.findings, &source_path, value, status, message);
				continue;
			}
			if setting == "enable_azure_ad_token_refresh" && value == &json!(true) {
				plan.findings.push(ImportFinding {
					source_path: format!("litellm_settings.{setting}"),
					status: ImportStatus::Approximate,
					message: "Azure models without a configured credential use agentgateway's implicit Azure credential chain, which can select a different identity than LiteLLM's default Azure credential"
						.to_string(),
				});
				continue;
			}
			let (status, message) = match setting.as_str() {
				"drop_params" => (ImportStatus::Manual, LITELLM_DROP_PARAMS_GUIDANCE),
				"modify_params" => (
					ImportStatus::Manual,
					"LiteLLM modify_params lets LiteLLM rewrite requests to satisfy provider constraints; agentgateway has no equivalent setting and it was not emitted",
				),
				_ => (
					ImportStatus::Unsupported,
					"No automatic mapping is available",
				),
			};
			plan.findings.push(ImportFinding {
				source_path: format!("litellm_settings.{setting}"),
				status,
				message: message.to_string(),
			});
		}
		report_unmapped_fields(
			&mut plan.findings,
			"",
			&config.other,
			ImportStatus::Unsupported,
			"Unrecognized LiteLLM top-level field was not emitted",
		);
		Ok(plan)
	}
}

const PROMPT_TEMPLATE_GUIDANCE: &str = "LiteLLM custom prompt templates are not supported and this setting was not emitted; agentgateway forwards chat messages without rendering them into a prompt string. Configure the chat template on the upstream model server for any model that relied on it";

fn report_litellm_response_cache(
	findings: &mut Vec<ImportFinding>,
	source_path: &str,
	value: &Value,
) {
	let message = match value.as_bool() {
		Some(true) => {
			"LiteLLM response caching was requested but was not preserved; configure a response-cache solution manually before relying on cached responses. Provider promptCaching is not equivalent to caching complete responses"
		},
		Some(false) => {
			"This LiteLLM response-cache flag is false and was not emitted; review other response-cache settings independently"
		},
		None => {
			"Expected a boolean response-cache flag; its value was not resolved or emitted. Review response caching manually"
		},
	};
	report_litellm_cache_value(findings, source_path, value, ImportStatus::Manual, message);
}

const CACHE_BACKEND_GUIDANCE: &str = "LiteLLM response-cache backend selection was not emitted; choose a response-cache solution manually. Provider promptCaching does not cache complete responses";

const CACHE_CONNECTION_GUIDANCE: &str = "LiteLLM response-cache connection or authentication settings were not emitted; configure connectivity and secret references in the chosen cache solution manually";

const CACHE_EXPIRATION_GUIDANCE: &str = "LiteLLM response-cache expiration was not preserved; review TTL units and backend defaults when configuring cache lifetime manually";

const CACHE_NAMESPACE_GUIDANCE: &str = "LiteLLM response-cache namespace was not preserved; configure cache-key isolation manually before sharing a cache backend";

const CACHE_OPERATION_GUIDANCE: &str = "LiteLLM response-cache operation selection was not preserved; review which API operations may reuse cached responses";

const CACHE_MODE_GUIDANCE: &str = "LiteLLM response-cache opt-in or opt-out behavior was not preserved; review which requests may read from or write to the cache";

fn cache_parameter_guidance(key: &str) -> Option<&'static str> {
	match key {
		"type" => Some(CACHE_BACKEND_GUIDANCE),
		"host" | "port" | "url" | "password" => Some(CACHE_CONNECTION_GUIDANCE),
		"ttl" | "default_in_memory_ttl" | "default_in_redis_ttl" => Some(CACHE_EXPIRATION_GUIDANCE),
		"namespace" => Some(CACHE_NAMESPACE_GUIDANCE),
		"supported_call_types" => Some(CACHE_OPERATION_GUIDANCE),
		"mode" => Some(CACHE_MODE_GUIDANCE),
		_ => None,
	}
}

fn report_litellm_cache_params(findings: &mut Vec<ImportFinding>, value: &Value) {
	let source_path = "litellm_settings.cache_params";
	let Some(params) = value.as_object() else {
		report_litellm_cache_value(
			findings,
			source_path,
			value,
			ImportStatus::Manual,
			"Expected a response-cache parameter mapping; it was not resolved or emitted. Review response caching manually",
		);
		return;
	};
	if params.is_empty() {
		report_litellm_cache_value(
			findings,
			source_path,
			value,
			ImportStatus::Manual,
			"Empty LiteLLM response-cache parameters were not emitted; review the source cache defaults before configuring response caching manually",
		);
	}
	for (key, value) in params {
		let message = cache_parameter_guidance(key);
		let (status, message) = match message {
			Some(message) => (ImportStatus::Manual, message),
			None => (
				ImportStatus::Unsupported,
				"No migration guidance is available for this response-cache parameter; it was not emitted. Review it in the chosen cache solution",
			),
		};
		report_litellm_cache_value(
			findings,
			&format!("{source_path}.{key}"),
			value,
			status,
			message,
		);
	}
}

fn report_litellm_cache_value(
	findings: &mut Vec<ImportFinding>,
	source_path: &str,
	value: &Value,
	status: ImportStatus,
	message: &str,
) {
	findings.push(ImportFinding {
		source_path: source_path.to_string(),
		status,
		message: message.to_string(),
	});
	match value {
		Value::Object(values) => {
			for (key, value) in values {
				report_litellm_cache_value(
					findings,
					&format!("{source_path}.{key}"),
					value,
					status,
					message,
				);
			}
		},
		Value::Array(values) => {
			for (index, value) in values.iter().enumerate() {
				report_litellm_cache_value(
					findings,
					&format!("{source_path}[{index}]"),
					value,
					status,
					message,
				);
			}
		},
		_ => {},
	}
}

fn report_litellm_database(findings: &mut Vec<ImportFinding>, source_path: &str) {
	findings.push(ImportFinding {
		source_path: source_path.to_string(),
		status: ImportStatus::Manual,
		message: "LiteLLM database configuration was not reused; generated config uses a new agentgateway SQLite database. Configure PostgreSQL manually if desired"
			.to_string(),
	});
}

const OTEL_GUIDANCE: &str = "LiteLLM OpenTelemetry export was not emitted; configure frontendPolicies.tracing with the collector host, protocol, and path, put exporter credentials in its policies, and set randomSampling because unsampled requests are not traced. Span names and attributes differ from LiteLLM's";

const PROMETHEUS_GUIDANCE: &str = "LiteLLM Prometheus settings were not emitted; agentgateway serves its own metrics at /metrics on config.statsAddr (port 15020 by default). Metric names and labels differ, so update scrape targets, dashboards, and alert rules manually";

const CALLBACK_GUIDANCE: &str = "agentgateway does not run LiteLLM callbacks and this one was not emitted. For a logging destination, export OTLP traces with frontendPolicies.tracing or access logs with frontendPolicies.accessLog.otlp to a collector that forwards to it";

const CALLBACK_SETTINGS_GUIDANCE: &str = "LiteLLM per-callback settings were not emitted; apply the equivalent option where the replacement export is configured";

const MESSAGE_LOGGING_GUIDANCE: &str = "LiteLLM turn_off_message_logging was not emitted; agentgateway logs and traces omit prompt and completion content unless added fields or frontendPolicies.accessLog.database.llm are configured to capture it";

const JSON_LOGS_GUIDANCE: &str =
	"LiteLLM json_logs was not emitted; set config.logging.format to json or text manually";

const ALERTING_GUIDANCE: &str = "agentgateway has no built-in alerting and LiteLLM alerting was not emitted; alert on agentgateway metrics or exported logs with an external alerting system";

fn litellm_observability_guidance(
	section: &str,
	setting: &str,
) -> Option<(ImportStatus, &'static str)> {
	Some(match (section, setting) {
		("litellm_settings", "callback_settings") => (ImportStatus::Manual, CALLBACK_SETTINGS_GUIDANCE),
		("litellm_settings", "turn_off_message_logging") => {
			(ImportStatus::Manual, MESSAGE_LOGGING_GUIDANCE)
		},
		("litellm_settings", "json_logs") | ("environment_variables", "JSON_LOGS") => {
			(ImportStatus::Manual, JSON_LOGS_GUIDANCE)
		},
		(
			"general_settings",
			"alerting" | "alerting_threshold" | "alert_types" | "alert_to_webhook_url" | "alerting_args",
		)
		| ("environment_variables", "SLACK_WEBHOOK_URL") => {
			(ImportStatus::Unsupported, ALERTING_GUIDANCE)
		},
		("litellm_settings", name)
			if name.starts_with("prometheus_") || name.starts_with("custom_prometheus_") =>
		{
			(ImportStatus::Manual, PROMETHEUS_GUIDANCE)
		},
		("environment_variables", name) if name.starts_with("PROMETHEUS_") => {
			(ImportStatus::Manual, PROMETHEUS_GUIDANCE)
		},
		("environment_variables", name) if name.starts_with("OTEL_") => {
			(ImportStatus::Manual, OTEL_GUIDANCE)
		},
		("environment_variables", name)
			if ["LANGFUSE_", "LANGSMITH_", "DD_"]
				.iter()
				.any(|prefix| name.starts_with(prefix)) =>
		{
			(ImportStatus::Unsupported, CALLBACK_GUIDANCE)
		},
		_ => return None,
	})
}

fn report_litellm_callbacks(findings: &mut Vec<ImportFinding>, source_path: &str, value: &Value) {
	let callbacks = match value {
		Value::Array(callbacks) if !callbacks.is_empty() => callbacks,
		// LiteLLM loads a string in `callbacks` as one custom callback; the other keys need a list.
		Value::String(_) if source_path == "litellm_settings.callbacks" => {
			return findings.push(ImportFinding {
				source_path: source_path.to_string(),
				status: ImportStatus::Unsupported,
				message: CALLBACK_GUIDANCE.to_string(),
			});
		},
		_ => {
			return findings.push(ImportFinding {
				source_path: source_path.to_string(),
				status: ImportStatus::Manual,
				message:
					"Expected a non-empty list of callback names; the value was not resolved or emitted"
						.to_string(),
			});
		},
	};
	for (index, callback) in callbacks.iter().enumerate() {
		let (status, message) = match callback.as_str() {
			Some("otel") => (ImportStatus::Manual, OTEL_GUIDANCE),
			Some("prometheus" | "prometheus_system") => (ImportStatus::Manual, PROMETHEUS_GUIDANCE),
			Some(_) => (ImportStatus::Unsupported, CALLBACK_GUIDANCE),
			None => (
				ImportStatus::Manual,
				"Expected a callback name; the entry was not resolved or emitted",
			),
		};
		findings.push(ImportFinding {
			source_path: format!("{source_path}[{index}]"),
			status,
			message: message.to_string(),
		});
	}
}

/// Classifies LiteLLM operational settings. None has a standalone equivalent that behaves the same,
/// so nothing is emitted for them.
fn litellm_operational_guidance(section: &str, setting: &str) -> Option<(ImportStatus, String)> {
	let (status, message) = match (section, setting) {
		("general_settings", "database_connection_pool_limit") => (
			ImportStatus::Manual,
			"LiteLLM database pool size was not reused because the generated config uses a new agentgateway SQLite database; set config.database.maxConnections if you configure PostgreSQL manually",
		),
		(
			"general_settings",
			"database_connection_timeout"
			| "database_connection_pool_timeout"
			| "database_connect_timeout"
			| "database_socket_timeout"
			| "database_max_idle_connection_lifetime"
			| "database_extra_connection_params"
			| "database_disable_prepared_statements",
		) => (
			ImportStatus::Unsupported,
			"LiteLLM database connection tuning was not emitted; agentgateway's config.database accepts only url and maxConnections",
		),
		(
			"general_settings",
			"max_in_flight_requests_per_worker"
			| "max_queued_requests_per_worker"
			| "admission_queue_timeout_seconds",
		) => (
			ImportStatus::Manual,
			"LiteLLM per-worker admission control was not emitted; review llm.policies.concurrencyLimit or frontendPolicies.http.maxConcurrentRequests, which reject requests over the limit instead of queueing them",
		),
		("general_settings", "ui_access_mode") => (
			ImportStatus::Manual,
			"LiteLLM admin UI access mode was not preserved; the generated config attaches the agentgateway UI to the default gateway without an access policy. Add ui.policies or remove ui",
		),
		(
			"general_settings",
			"store_model_in_db" | "supported_db_objects" | "proxy_config_reload_interval_seconds",
		) => (
			ImportStatus::Manual,
			"LiteLLM database-stored configuration settings were not emitted; models and other objects LiteLLM loads from its database when store_model_in_db is enabled are not in this file and were not imported",
		),
		("environment_variables", "HOST" | "PORT" | "SSL_KEYFILE_PATH" | "SSL_CERTFILE_PATH") => (
			ImportStatus::Manual,
			"it was not emitted. Set gateways.default.port, gateways.default.bindAddress, and gateways.default.tls to match how LiteLLM is started",
		),
		("environment_variables", "NUM_WORKERS") => (
			ImportStatus::Manual,
			"agentgateway runs as one process. Review config.workerThreads",
		),
		("environment_variables", "KEEPALIVE_TIMEOUT") => (
			ImportStatus::Manual,
			"review frontendPolicies.http.http1IdleTimeout",
		),
		("environment_variables", "LIMIT_CONCURRENCY") => (
			ImportStatus::Manual,
			"review frontendPolicies.http.maxConcurrentRequests, which counts in-flight requests where LiteLLM also counts accepted connections",
		),
		("environment_variables", "MAX_REQUEST_HEADER_SIZE") => (
			ImportStatus::Unsupported,
			"agentgateway has no HTTP/1 header byte limit; frontendPolicies.http.http1MaxHeaders limits the header count and http2MaxHeaderSize applies to HTTP/2 only",
		),
		(
			"environment_variables",
			"MAX_REQUESTS_BEFORE_RESTART"
			| "MAX_REQUESTS_BEFORE_RESTART_JITTER"
			| "TIMEOUT_WORKER_HEALTHCHECK",
		) => (
			ImportStatus::Unsupported,
			"agentgateway has no worker processes to recycle or health check",
		),
		_ => return None,
	};
	if section == "environment_variables" {
		return Some((
			status,
			format!(
				"LiteLLM takes this server start-up option from the command line or process environment before it applies environment_variables, so this entry does not configure the LiteLLM server; {message}"
			),
		));
	}
	Some((status, message.to_string()))
}

/// Maps LiteLLM router-level cooldown settings onto an agentgateway health eviction policy.
///
/// LiteLLM cools a deployment down globally, whereas agentgateway attaches outlier detection to
/// each model backend, so the resolved policy is applied to every emitted model via
/// [`ImportPlan::model_health`]. Deployments with their own `cooldown_time` and exception-specific
/// `allowed_fails_policy` thresholds are left for manual migration.
fn apply_litellm_health(router_settings: &Map<String, Value>, plan: &mut ImportPlan) {
	if router_settings.contains_key("allowed_fails_policy") {
		plan.findings.push(ImportFinding {
			source_path: "router_settings.allowed_fails_policy".to_string(),
			status: ImportStatus::Manual,
			message: "LiteLLM exception-specific allowed_fails_policy thresholds conflict with the single model health eviction threshold and were not mapped"
				.to_string(),
		});
	}

	if let Some(disabled) = router_settings.get("disable_cooldowns") {
		match disabled.as_bool() {
			Some(true) => {
				// Priority failover enables eviction by default when no health policy is set, so
				// omitting `health` only matches LiteLLM when no fallbacks were imported.
				let has_failover = plan
					.routes
					.values()
					.any(|route| !route.fallback_groups.is_empty());
				let (status, message) = if has_failover {
					(
						ImportStatus::Manual,
						"LiteLLM cooldowns are disabled, but agentgateway enables eviction by default for priority failover routes; disable eviction on the generated fallback routes manually",
					)
				} else {
					(
						ImportStatus::Exact,
						"LiteLLM cooldowns are disabled; no model health eviction policy was emitted",
					)
				};
				plan.findings.push(ImportFinding {
					source_path: "router_settings.disable_cooldowns".to_string(),
					status,
					message: message.to_string(),
				});
				report_unmapped_litellm_health(
					router_settings,
					status,
					"LiteLLM cooldowns are disabled",
					&mut plan.findings,
				);
				return;
			},
			Some(false) => plan.findings.push(ImportFinding {
				source_path: "router_settings.disable_cooldowns".to_string(),
				status: ImportStatus::Exact,
				message: "LiteLLM cooldowns remain enabled".to_string(),
			}),
			None => {
				plan.findings.push(ImportFinding {
					source_path: "router_settings.disable_cooldowns".to_string(),
					status: ImportStatus::Manual,
					message:
						"LiteLLM disable_cooldowns must be a boolean; model health settings were not mapped"
							.to_string(),
				});
				report_unmapped_litellm_health(
					router_settings,
					ImportStatus::Manual,
					"disable_cooldowns is not a boolean",
					&mut plan.findings,
				);
				return;
			},
		}
	}

	if router_settings.contains_key("allowed_fails_policy") {
		report_unmapped_litellm_health(
			router_settings,
			ImportStatus::Manual,
			"allowed_fails_policy requires manual migration",
			&mut plan.findings,
		);
		return;
	}

	let allowed_fails = router_settings.get("allowed_fails");
	let cooldown_time = router_settings.get("cooldown_time");
	let (Some(allowed_fails), Some(cooldown_time)) = (allowed_fails, cooldown_time) else {
		if allowed_fails.is_some() {
			plan.findings.push(ImportFinding {
				source_path: "router_settings.allowed_fails".to_string(),
				status: ImportStatus::Manual,
				message: "LiteLLM allowed_fails requires cooldown_time before a model health eviction policy can be mapped"
					.to_string(),
			});
		}
		if cooldown_time.is_some() {
			plan.findings.push(ImportFinding {
				source_path: "router_settings.cooldown_time".to_string(),
				status: ImportStatus::Manual,
				message: "LiteLLM cooldown_time requires allowed_fails before a model health eviction policy can be mapped"
					.to_string(),
			});
		}
		return;
	};

	let consecutive_failures = allowed_fails
		.as_i64()
		.and_then(|value| i32::try_from(value).ok())
		.filter(|count| *count >= 0)
		.and_then(|count| count.checked_add(1));
	let cooldown_seconds = cooldown_time.as_i64().filter(|seconds| *seconds > 0);
	if consecutive_failures.is_none() || cooldown_seconds.is_none() {
		plan.findings.push(ImportFinding {
			source_path: "router_settings.allowed_fails".to_string(),
			status: ImportStatus::Manual,
			message: if consecutive_failures.is_none() {
				"LiteLLM allowed_fails must be a non-negative integer whose value plus one fits the agentgateway threshold and was not mapped"
					.to_string()
			} else {
				"LiteLLM allowed_fails was not mapped because cooldown_time is invalid".to_string()
			},
		});
		plan.findings.push(ImportFinding {
			source_path: "router_settings.cooldown_time".to_string(),
			status: ImportStatus::Manual,
			message: if cooldown_seconds.is_none() {
				"LiteLLM cooldown_time must be a positive integer number of seconds and was not mapped"
					.to_string()
			} else {
				"LiteLLM cooldown_time was not mapped because allowed_fails is invalid".to_string()
			},
		});
		return;
	}

	let consecutive_failures = consecutive_failures.expect("validated above");
	let cooldown_seconds = cooldown_seconds.expect("validated above");
	plan.model_health = Some(json!({
		"eviction": {
			"consecutiveFailures": consecutive_failures,
			"duration": format!("{cooldown_seconds}s"),
		}
	}));
	plan.findings.push(ImportFinding {
		source_path: "router_settings.allowed_fails".to_string(),
		status: ImportStatus::Approximate,
		message: "Mapped LiteLLM allowed_fails + 1 to the model health eviction consecutiveFailures threshold; agentgateway counts consecutive failures rather than failures within a window"
			.to_string(),
	});
	plan.findings.push(ImportFinding {
		source_path: "router_settings.cooldown_time".to_string(),
		status: ImportStatus::Approximate,
		message: "Mapped LiteLLM cooldown_time to the model health eviction duration".to_string(),
	});
}

/// Records `allowed_fails` and `cooldown_time` when they are consumed without emitting a policy.
fn report_unmapped_litellm_health(
	router_settings: &Map<String, Value>,
	status: ImportStatus,
	reason: &str,
	findings: &mut Vec<ImportFinding>,
) {
	for setting in ["allowed_fails", "cooldown_time"] {
		if router_settings.contains_key(setting) {
			findings.push(ImportFinding {
				source_path: format!("router_settings.{setting}"),
				status,
				message: format!("LiteLLM {setting} was not mapped because {reason}"),
			});
		}
	}
}

impl LiteLlmCredentials {
	fn parse(entries: Vec<Value>, findings: &mut Vec<ImportFinding>) -> Self {
		let mut parsed = Vec::new();
		let mut counts = HashMap::<String, usize>::new();
		for (index, entry) in entries.into_iter().enumerate() {
			let source_path = format!("credential_list[{index}]");
			let Value::Object(mut entry) = entry else {
				findings.push(ImportFinding {
					source_path,
					status: ImportStatus::Unsupported,
					message: "LiteLLM credential entry must be an object and was not emitted".to_string(),
				});
				continue;
			};
			let name = match entry.remove("credential_name") {
				Some(Value::String(name)) if !name.is_empty() => name,
				_ => {
					findings.push(ImportFinding {
						source_path: format!("{source_path}.credential_name"),
						status: ImportStatus::Unsupported,
						message: "LiteLLM credential_name must be a non-empty string and was not emitted"
							.to_string(),
					});
					continue;
				},
			};
			let mut credential_values = match entry.remove("credential_values") {
				Some(Value::Object(values)) => values,
				_ => {
					findings.push(ImportFinding {
						source_path: format!("{source_path}.credential_values"),
						status: ImportStatus::Unsupported,
						message: "LiteLLM credential_values must be an object and was not emitted".to_string(),
					});
					continue;
				},
			};
			let mut credential_info = match entry.remove("credential_info") {
				None => Map::new(),
				Some(Value::Object(info)) => info,
				Some(_) => {
					findings.push(ImportFinding {
						source_path: format!("{source_path}.credential_info"),
						status: ImportStatus::Manual,
						message: "LiteLLM credential_info must be an object and was not used".to_string(),
					});
					Map::new()
				},
			};
			let provider_hint = match credential_info.remove("provider") {
				None => None,
				Some(Value::String(provider)) => Some(provider),
				Some(_) => {
					findings.push(ImportFinding {
						source_path: format!("{source_path}.credential_info.provider"),
						status: ImportStatus::Manual,
						message: "LiteLLM credential provider metadata must be a string and was not used"
							.to_string(),
					});
					None
				},
			};
			report_unmapped_fields(
				findings,
				&format!("{source_path}.credential_info"),
				&credential_info,
				ImportStatus::Manual,
				"LiteLLM credential metadata requires manual review and was not emitted",
			);
			report_unmapped_fields(
				findings,
				&source_path,
				&entry,
				ImportStatus::Unsupported,
				"Unrecognized LiteLLM credential field was not emitted",
			);

			let mut params = Map::new();
			let base_key = azure_base_key(&credential_values);
			move_litellm_provider_params(&mut credential_values, &mut params);
			let azure_auth = LITELLM_AZURE_AUTH_PARAMS
				.into_iter()
				.filter_map(|key| Some((key.to_string(), credential_values.remove(key)?)))
				.collect();
			let extra_headers = take_litellm_extra_headers(
				&mut credential_values,
				&format!("{source_path}.credential_values"),
				findings,
			);
			let organization = take_litellm_organization(
				&mut credential_values,
				&format!("{source_path}.credential_values.organization"),
				findings,
			);
			report_unmapped_fields(
				findings,
				&format!("{source_path}.credential_values"),
				&credential_values,
				ImportStatus::Manual,
				"LiteLLM credential value requires manual review and was not emitted",
			);
			*counts.entry(name.clone()).or_default() += 1;
			parsed.push(LiteLlmCredential {
				name,
				source_path,
				provider_hint,
				params,
				base_key,
				azure_auth,
				upstream_headers: LiteLlmUpstreamHeaders {
					organization,
					extra_headers,
				},
			});
		}

		let ambiguous = counts
			.iter()
			.filter(|(_, count)| **count > 1)
			.map(|(name, _)| name.clone())
			.collect::<HashSet<_>>();
		let mut credentials = IndexMap::new();
		for credential in parsed {
			if ambiguous.contains(&credential.name) {
				findings.push(ImportFinding {
					source_path: format!("{}.credential_name", credential.source_path),
					status: ImportStatus::Unsupported,
					message: format!(
						"LiteLLM credential name {:?} is duplicated and cannot be resolved safely",
						credential.name
					),
				});
			} else {
				credentials.insert(credential.name.clone(), credential);
			}
		}
		Self {
			entries: credentials,
			ambiguous,
			used: HashSet::new(),
			emitted: HashMap::new(),
			reported_request_headers: HashSet::new(),
			reported_organization_providers: HashSet::new(),
		}
	}

	fn report_unused(&self, findings: &mut Vec<ImportFinding>) {
		for credential in self.entries.values() {
			if !self.used.contains(&credential.name) {
				findings.push(ImportFinding {
					source_path: credential.source_path.clone(),
					status: ImportStatus::Manual,
					message: format!(
						"LiteLLM credential {:?} is not referenced by an imported model and was not emitted",
						credential.name
					),
				});
			}
		}
	}

	fn apply(
		&mut self,
		source: &str,
		model_source_path: &str,
		credential_name: &str,
		model_upstream_headers: &LiteLlmUpstreamHeaders,
		model: &mut ImportedModel,
		plan: &mut ImportPlan,
	) {
		let reference_path = format!("{model_source_path}.litellm_params.litellm_credential_name");
		if self.ambiguous.contains(credential_name) {
			plan.findings.push(ImportFinding {
				source_path: reference_path,
				status: ImportStatus::Unsupported,
				message: format!(
					"LiteLLM credential {credential_name:?} is duplicated and was not applied"
				),
			});
			return;
		}
		let Some(credential) = self.entries.get(credential_name) else {
			plan.findings.push(ImportFinding {
				source_path: reference_path,
				status: ImportStatus::Unsupported,
				message: format!(
					"LiteLLM credential {credential_name:?} is not defined and was not applied"
				),
			});
			return;
		};
		let first_use = self.used.insert(credential.name.clone());

		let ImportedModelProvider::Inline(provider) = &model.provider else {
			return;
		};
		let provider = provider.clone();
		if let Some(provider_hint) = &credential.provider_hint {
			match map_provider(provider_hint) {
			Some(mapped) if mapped == provider => {},
			Some(mapped) => plan.findings.push(ImportFinding {
				source_path: format!("{}.credential_info.provider", credential.source_path),
				status: ImportStatus::Manual,
				message: format!(
					"Credential provider metadata maps to {mapped:?}, but the referencing model uses {provider:?}; the model provider was retained"
				),
			}),
			None => plan.findings.push(ImportFinding {
				source_path: format!("{}.credential_info.provider", credential.source_path),
				status: ImportStatus::Manual,
				message: format!(
					"Credential provider metadata {provider_hint:?} is not recognized; the referencing model provider was retained"
				),
			}),
		}
		}

		let can_reference = model
			.params
			.iter()
			.filter(|(key, _)| key.as_str() != "model")
			.all(|(key, value)| credential.params.get(key) == Some(value));
		let mut organization_findings = Vec::new();
		let credential_request_headers = request_headers_for_provider(
			&provider,
			credential.upstream_headers.organization.value.as_deref(),
			&credential.upstream_headers.extra_headers.values,
			&format!("{}.credential_values.organization", credential.source_path),
			&mut organization_findings,
		);
		let credential_organization_emitted =
			can_reference || !model_upstream_headers.organization.present;
		if credential_organization_emitted
			&& credential.upstream_headers.organization.value.is_some()
			&& self
				.reported_organization_providers
				.insert((credential.name.clone(), provider.clone()))
		{
			plan.findings.extend(organization_findings);
		}
		let credential_extra_headers_emitted =
			can_reference || !model_upstream_headers.extra_headers.present;
		if credential_extra_headers_emitted
			&& self
				.reported_request_headers
				.insert(credential.name.clone())
		{
			plan.findings.extend(
				credential
					.upstream_headers
					.extra_headers
					.exact_findings
					.iter()
					.cloned(),
			);
		}
		if credential.params.is_empty() && credential_request_headers.is_empty() {
			let (status, message) = if provider == "azure" && !credential.azure_auth.is_empty() {
				(
					ImportStatus::Exact,
					"holds only Entra ID values, each reported at its own path",
				)
			} else {
				(
					ImportStatus::Manual,
					"contains no supported provider values and was not applied",
				)
			};
			plan.findings.push(ImportFinding {
				source_path: reference_path,
				status,
				message: format!("LiteLLM credential {credential_name:?} {message}"),
			});
			return;
		}

		let organization = if model_upstream_headers.organization.present {
			model_upstream_headers.organization.value.as_deref()
		} else {
			credential.upstream_headers.organization.value.as_deref()
		};
		let extra_headers = if model_upstream_headers.extra_headers.present {
			&model_upstream_headers.extra_headers.values
		} else {
			&credential.upstream_headers.extra_headers.values
		};
		model.request_headers = build_request_headers(&provider, organization, extra_headers);
		model.request_headers_override_defaults = model_upstream_headers.any_present();
		if first_use {
			plan.findings.push(ImportFinding {
				source_path: credential.source_path.clone(),
				status: ImportStatus::Exact,
				message: format!("Imported supported values from LiteLLM credential {credential_name:?}"),
			});
		}

		if can_reference {
			model
				.params
				.retain(|key, _| key == "model" || !credential.params.contains_key(key));
			if !model.request_headers_override_defaults {
				model.request_headers.clear();
			}
			let key = (credential.name.clone(), provider.clone());
			let provider_name = if let Some(provider_name) = self.emitted.get(&key) {
				provider_name.clone()
			} else {
				let provider_name =
					unique_imported_provider_name(source, &credential.name, &plan.providers);
				plan.providers.push(ImportedProvider {
					name: provider_name.clone(),
					provider,
					params: credential.params.clone(),
					request_headers: credential_request_headers,
					auth: None,
				});
				self.emitted.insert(key, provider_name.clone());
				provider_name
			};
			model.provider = ImportedModelProvider::Reference(provider_name.clone());
			plan.findings.push(ImportFinding {
			source_path: reference_path,
			status: ImportStatus::Exact,
			message: format!(
				"Mapped LiteLLM credential {credential_name:?} to reusable agentgateway provider {provider_name:?}"
			),
		});
		} else {
			let model_params = std::mem::take(&mut model.params);
			model.params = credential.params.clone();
			model.params.extend(model_params);
			plan.findings.push(ImportFinding {
			source_path: reference_path,
			status: ImportStatus::Approximate,
			message: format!(
				"Applied LiteLLM credential {credential_name:?} inline because model-level provider parameters override the shared credential"
			),
		});
		}
	}
}

fn import_litellm_model(
	name: String,
	model: LiteLlmModel,
	source_path: &str,
	use_rpm_weights: bool,
	credential: Option<&LiteLlmCredential>,
	environment: Option<&Value>,
	aws_credentials: &HashSet<String>,
	aws_environment: bool,
	router_defaults: &Map<String, Value>,
	findings: &mut Vec<ImportFinding>,
) -> Option<(
	String,
	ImportedModel,
	Option<String>,
	LiteLlmUpstreamHeaders,
)> {
	let LiteLlmModel {
		model_name: public_name,
		litellm_params: mut params,
		mut model_info,
		other,
	} = model;
	if let Some(mode) = model_info.remove("mode") {
		// Resolved here so a deployment that is not emitted below still gets a mode finding.
		let provider = params
			.get("model")
			.map_or(Some(public_name.as_str()), Value::as_str)
			.and_then(|model| map_provider(split_provider(model).0));
		report_litellm_mode(findings, source_path, &mode, provider);
	}
	if let Some(tokenizer) = model_info.remove("custom_tokenizer") {
		report_litellm_cache_value(
			findings,
			&format!("{source_path}.model_info.custom_tokenizer"),
			&tokenizer,
			ImportStatus::Unsupported,
			"LiteLLM custom tokenizers are not supported and this setting was not emitted; agentgateway estimates input tokens with a built-in tokenizer and does not load Hugging Face tokenizers. Review anything that depends on LiteLLM token counts for this model",
		);
	}
	let loaded = import_litellm_model_info(&model_info, source_path, environment, findings);
	report_unmapped_fields(
		findings,
		source_path,
		&other,
		ImportStatus::Unsupported,
		"Unrecognized LiteLLM model field was not emitted",
	);
	for key in [
		"initial_prompt_value",
		"roles",
		"final_prompt_value",
		"bos_token",
		"eos_token",
	] {
		if let Some(value) = params.remove(key) {
			report_litellm_cache_value(
				findings,
				&format!("{source_path}.litellm_params.{key}"),
				&value,
				ImportStatus::Unsupported,
				PROMPT_TEMPLATE_GUIDANCE,
			);
		}
	}
	if !loaded {
		return None;
	}
	let model_id = match params.remove("model") {
		Some(Value::String(model)) => model,
		Some(_) => {
			findings.push(ImportFinding {
				source_path: format!("{source_path}.litellm_params.model"),
				status: ImportStatus::Unsupported,
				message: "LiteLLM model must be a string and was not emitted".to_string(),
			});
			return None;
		},
		None => public_name.clone(),
	};
	let credential_name = match params.remove("litellm_credential_name") {
		None => None,
		Some(Value::String(name)) if !name.is_empty() => Some(name),
		Some(_) => {
			findings.push(ImportFinding {
				source_path: format!("{source_path}.litellm_params.litellm_credential_name"),
				status: ImportStatus::Unsupported,
				message: "LiteLLM credential reference must be a non-empty string and was not applied"
					.to_string(),
			});
			None
		},
	};
	let custom_provider = params
		.get("custom_llm_provider")
		.and_then(Value::as_str)
		.filter(|provider| !provider.is_empty())
		.map(str::to_string);
	let (provider_prefix, upstream_model) = match &custom_provider {
		// LiteLLM keeps the whole model name unless it starts with the named provider.
		Some(provider) => (
			provider.as_str(),
			model_id
				.strip_prefix(provider.as_str())
				.and_then(|model| model.strip_prefix('/'))
				.unwrap_or(&model_id),
		),
		None => split_provider(&model_id),
	};
	for (path, pattern, configured_pattern) in [
		(
			format!("{source_path}.model_name"),
			public_name.as_str(),
			public_name.as_str(),
		),
		(
			format!("{source_path}.litellm_params.model"),
			upstream_model,
			model_id.as_str(),
		),
	] {
		if !is_supported_model_pattern(pattern) {
			findings.push(ImportFinding {
				source_path: path,
				status: ImportStatus::Unsupported,
				message: format!(
					"LiteLLM model wildcard pattern {configured_pattern:?} must contain at most one wildcard, at the beginning or end; the model was not emitted"
				),
			});
			return None;
		}
	}
	let Some(provider) = map_provider(provider_prefix) else {
		let field = if custom_provider.is_some() {
			"custom_llm_provider"
		} else {
			"model"
		};
		findings.push(ImportFinding {
			source_path: format!("{source_path}.litellm_params.{field}"),
			status: ImportStatus::Unsupported,
			message: format!("LiteLLM provider {provider_prefix:?} is not supported by this importer"),
		});
		return None;
	};
	if upstream_model.contains('*') && upstream_model != "*" && upstream_model != public_name.as_str()
	{
		findings.push(ImportFinding {
			source_path: format!("{source_path}.litellm_params.model"),
			status: ImportStatus::Unsupported,
			message: format!(
				"LiteLLM upstream wildcard rewrite from public model pattern {public_name:?} to upstream model pattern {model_id:?} cannot be represented safely and the model was not emitted"
			),
		});
		return None;
	}
	let has_api_key = params.contains_key("api_key")
		|| credential.is_some_and(|credential| credential.params.contains_key("apiKey"));
	if provider != "azure"
		&& let Some(credential) = credential
	{
		report_unmapped_fields(
			findings,
			&format!("{}.credential_values", credential.source_path),
			&credential.azure_auth,
			ImportStatus::Manual,
			"LiteLLM credential value requires manual review and was not emitted",
		);
	}
	let auth = match provider {
		"azure" => {
			take_litellm_azure_auth(&mut params, credential, has_api_key, source_path, findings).ok()?
		},
		// The credential's AWS values are not mapped, so the model would sign with the ambient identity.
		"bedrock"
			if credential_name
				.as_ref()
				.is_some_and(|name| aws_credentials.contains(name)) =>
		{
			findings.push(ImportFinding {
				source_path: format!("{source_path}.litellm_params.litellm_credential_name"),
				status: ImportStatus::Manual,
				message: "AWS credential values in LiteLLM credential_list are not mapped; the model was not emitted".to_string(),
			});
			return None;
		},
		"bedrock" if aws_environment => {
			findings.push(ImportFinding {
				source_path: source_path.to_string(),
				status: ImportStatus::Manual,
				message: "LiteLLM environment_variables set AWS credential fallbacks that are not mapped; the model was not emitted".to_string(),
			});
			return None;
		},
		"bedrock" => take_litellm_bedrock_auth(&mut params, source_path, findings).ok()?,
		_ => None,
	};

	let mut output_params = Map::new();
	if !upstream_model.contains('*') {
		output_params.insert("model".to_string(), json!(upstream_model));
	}
	move_litellm_provider_params(&mut params, &mut output_params);
	if custom_provider.is_some() {
		params.remove("custom_llm_provider");
		findings.push(ImportFinding {
			source_path: format!("{source_path}.litellm_params.custom_llm_provider"),
			status: ImportStatus::Exact,
			message: format!("Used custom_llm_provider to select the {provider} provider"),
		});
	}
	let organization = take_litellm_organization(
		&mut params,
		&format!("{source_path}.litellm_params.organization"),
		findings,
	);
	let extra_headers = take_litellm_extra_headers(
		&mut params,
		&format!("{source_path}.litellm_params"),
		findings,
	);
	findings.extend(extra_headers.exact_findings.iter().cloned());
	let model_upstream_headers = LiteLlmUpstreamHeaders {
		organization,
		extra_headers,
	};
	let request_headers = request_headers_for_provider(
		provider,
		model_upstream_headers.organization.value.as_deref(),
		&model_upstream_headers.extra_headers.values,
		&format!("{source_path}.litellm_params.organization"),
		findings,
	);

	let params_cooldown_override = params.remove("cooldown_time").is_some();
	let health_override = params_cooldown_override
		|| ["cooldown_time", "allowed_fails", "allowed_fails_policy"]
			.iter()
			.any(|key| model_info.contains_key(*key));
	if params_cooldown_override {
		findings.push(ImportFinding {
			source_path: format!("{source_path}.litellm_params.cooldown_time"),
			status: ImportStatus::Manual,
			message: "Per-deployment LiteLLM cooldown_time was not mapped; router-level model health is not applied to this deployment"
				.to_string(),
		});
	}

	let rpm = params.remove("rpm");
	let tpm = params.remove("tpm");
	if tpm.is_some() {
		findings.push(ImportFinding {
			source_path: format!("{source_path}.litellm_params.tpm"),
			status: ImportStatus::Manual,
			message: "TPM capacity is not mapped automatically".to_string(),
		});
	}
	let parsed_rpm = rpm
		.as_ref()
		.and_then(Value::as_u64)
		.and_then(|value| usize::try_from(value).ok())
		.filter(|value| *value > 0);
	let weight = if use_rpm_weights && tpm.is_none() {
		parsed_rpm.unwrap_or(1)
	} else {
		1
	};
	if rpm.is_some() {
		let (status, message) = if parsed_rpm.is_none() {
			(
				ImportStatus::Manual,
				"RPM must be a positive integer and was not mapped".to_string(),
			)
		} else if !use_rpm_weights {
			(
				ImportStatus::Manual,
				"RPM capacity was not converted because the routing strategy is not simple-shuffle"
					.to_string(),
			)
		} else if tpm.is_some() {
			(
				ImportStatus::Manual,
				"RPM was not converted because the deployment also specifies unmapped TPM capacity"
					.to_string(),
			)
		} else {
			(
				ImportStatus::Approximate,
				"Used RPM as the relative weight for generated weighted routes".to_string(),
			)
		};
		findings.push(ImportFinding {
			source_path: format!("{source_path}.litellm_params.rpm"),
			status,
			message,
		});
	}
	let mut defaults = Map::new();
	for key in LITELLM_REQUEST_DEFAULTS {
		let param_path = format!("{source_path}.litellm_params.{key}");
		let value = match (router_defaults.get(key), params.remove(key)) {
			(Some(router_default), deployment_default) => {
				if deployment_default.is_some() {
					findings.push(ImportFinding {
						source_path: param_path,
						status: ImportStatus::Manual,
						message: format!(
							"Shadowed by router_settings.default_litellm_params.{key}, which LiteLLM applies ahead of deployment values; the deployment value was not emitted"
						),
					});
				}
				Some(router_default.clone()).filter(|value| !value.is_null())
			},
			(None, Some(value)) => {
				let (status, message, value) = litellm_request_default(key, value);
				findings.push(ImportFinding {
					source_path: param_path,
					status,
					message: message.to_string(),
				});
				value
			},
			(None, None) => None,
		};
		if let Some(value) = value {
			defaults.insert(key.to_string(), value);
		}
	}
	for key in ["drop_params", "additional_drop_params"] {
		if params.remove(key).is_some() {
			findings.push(ImportFinding {
				source_path: format!("{source_path}.litellm_params.{key}"),
				status: ImportStatus::Manual,
				message: LITELLM_DROP_PARAMS_GUIDANCE.to_string(),
			});
		}
	}
	report_unmapped_fields(
		findings,
		&format!("{source_path}.litellm_params"),
		&params,
		ImportStatus::Manual,
		"LiteLLM parameter requires manual review and was not emitted",
	);
	findings.push(ImportFinding {
		source_path: source_path.to_string(),
		status: ImportStatus::Exact,
		message: format!("Imported model deployment for {public_name}"),
	});
	Some((
		public_name,
		ImportedModel {
			id: None,
			name,
			provider: ImportedModelProvider::Inline(provider.to_string()),
			params: output_params,
			defaults,
			request_headers,
			request_headers_override_defaults: false,
			auth,
			weight,
			inherits_model_health: !health_override,
		},
		credential_name,
		model_upstream_headers,
	))
}

fn litellm_model_id(id: &Value) -> Option<String> {
	match id {
		// LiteLLM resolves `os.environ/` references and agentgateway expands `$` in its config.
		Value::String(id) if !id.is_empty() && !id.starts_with("os.environ/") && !id.contains('$') => {
			Some(id.clone())
		},
		// LiteLLM converts integer and boolean ids to strings.
		Value::Number(id) if !id.is_f64() => Some(id.to_string()),
		Value::Bool(id) => Some(if *id { "True" } else { "False" }.to_string()),
		_ => None,
	}
}

/// Returns the `supported_environments` list, or `None` when LiteLLM rejects it.
fn litellm_supported_environments(value: &Value) -> Option<&Vec<Value>> {
	value.as_array().filter(|supported| {
		!supported.is_empty()
			&& supported.iter().all(|entry| {
				matches!(
					entry.as_str(),
					Some("development" | "staging" | "production")
				)
			})
	})
}

/// Reports every `model_info` field except a usable id, which the caller reports once it knows
/// which deployments are emitted. Returns `false` when LiteLLM would not load the deployment.
fn import_litellm_model_info(
	model_info: &Map<String, Value>,
	source_path: &str,
	environment: Option<&Value>,
	findings: &mut Vec<ImportFinding>,
) -> bool {
	let mut loaded = true;
	for (key, value) in model_info {
		let (status, message) = match key.as_str() {
			"id" => match litellm_model_id(value) {
				Some(_) => continue,
				None if value.is_array() || value.is_object() || value.is_f64() => {
					loaded = false;
					(
						ImportStatus::Unsupported,
						"LiteLLM deployment id must be a string or an integer; LiteLLM does not load this deployment and it was not emitted"
							.to_string(),
					)
				},
				None => (
					ImportStatus::Manual,
					"LiteLLM deployment id cannot be used as an agentgateway model id and was not emitted"
						.to_string(),
				),
			},
			"access_groups" => (
				ImportStatus::Manual,
				"LiteLLM model access groups were not converted; no authorization was emitted, so access to this model is not limited to those groups"
					.to_string(),
			),
			"supported_environments" if !value.is_null() => {
				match (litellm_supported_environments(value), environment) {
					(None, _) => {
						loaded = false;
						(
							ImportStatus::Unsupported,
							"LiteLLM supported_environments is not a list of one or more of development, staging or production; LiteLLM does not load this deployment and it was not emitted"
								.to_string(),
						)
					},
					(Some(_), None) => (
						ImportStatus::Manual,
						format!(
							"LiteLLM loads this deployment only when LITELLM_ENVIRONMENT is one of {value}; this file does not set it to a literal value, so the deployment was imported for every environment"
						),
					),
					(Some(supported), Some(environment)) if supported.contains(environment) => (
						ImportStatus::Exact,
						format!(
							"LITELLM_ENVIRONMENT is {environment} in this file and the deployment supports it"
						),
					),
					(Some(_), Some(environment)) => {
						loaded = false;
						(
							ImportStatus::Exact,
							format!(
								"LITELLM_ENVIRONMENT is {environment} in this file, which is not one of the deployment's supported environments; LiteLLM does not load this deployment and it was not emitted"
							),
						)
					},
				}
			},
			_ => (
				ImportStatus::Manual,
				"LiteLLM model metadata requires manual review and was not emitted".to_string(),
			),
		};
		findings.push(ImportFinding {
			source_path: format!("{source_path}.model_info.{key}"),
			status,
			message,
		});
	}
	loaded
}

/// Reports whether agentgateway serves the operation named by LiteLLM `model_info.mode` for the
/// deployment's provider. LiteLLM does not restrict endpoints by mode, so the model is emitted either way.
fn report_litellm_mode(
	findings: &mut Vec<ImportFinding>,
	source_path: &str,
	mode: &Value,
	provider: Option<&str>,
) {
	let (status, message) = match (mode.as_str(), provider) {
		(None, _) => (
			ImportStatus::Unsupported,
			"LiteLLM mode must be a string and was not evaluated".to_string(),
		),
		(Some(mode), None) => (
			ImportStatus::Manual,
			format!("LiteLLM mode {mode:?} was not evaluated because the deployment was not emitted"),
		),
		(Some("chat"), Some("perplexity")) => (
			ImportStatus::Unsupported,
			"agentgateway serves provider perplexity only on /v1/responses; LiteLLM chat mode requests to /v1/chat/completions will fail"
				.to_string(),
		),
		(Some("chat"), Some(_)) => (
			ImportStatus::Exact,
			"LiteLLM chat mode needs no agentgateway setting".to_string(),
		),
		(Some("responses"), Some(_)) => (
			ImportStatus::Manual,
			"LiteLLM responses mode sends chat requests to the upstream Responses API; agentgateway does not pin this per model, so clients must call /v1/responses where the provider serves it"
				.to_string(),
		),
		(Some(mode @ ("embedding" | "rerank")), Some(provider)) => {
			let path = if mode == "embedding" { "/v1/embeddings" } else { "/v1/rerank" };
			// Exact only where a LiteLLM proxy and agentgateway were observed sending the same upstream request.
			match (mode, provider) {
				("embedding", "openAI" | "mistral" | "openrouter" | "togetherai" | "fireworks" | "nebius")
				| ("rerank", "cohere" | "togetherai" | "fireworks") => (
					ImportStatus::Exact,
					format!("agentgateway serves LiteLLM {mode} mode for provider {provider} on {path}"),
				),
				("embedding", "azure" | "gemini" | "bedrock" | "vertex" | "cohere" | "ollama" | "deepinfra")
				| ("rerank", "openAI" | "azure" | "bedrock" | "vertex" | "openrouter") => (
					ImportStatus::Approximate,
					format!(
						"agentgateway serves LiteLLM {mode} mode for provider {provider} on {path}; the upstream request can differ from LiteLLM's"
					),
				),
				_ => (
					ImportStatus::Unsupported,
					format!(
						"agentgateway does not serve {path} for provider {provider}; LiteLLM {mode} mode requests to this model will fail"
					),
				),
			}
		},
		(
			Some(
				mode @ ("completion" | "image_generation" | "audio_transcription" | "audio_speech" | "ocr"),
			),
			Some(_),
		) => (
			ImportStatus::Manual,
			format!(
				"agentgateway forwards LiteLLM {mode} mode requests unmodified, without translation or guardrails; confirm the provider accepts them in OpenAI format"
			),
		),
		(Some(mode), Some(_)) => (
			ImportStatus::Unsupported,
			format!("LiteLLM mode {mode:?} has no agentgateway model-serving endpoint"),
		),
	};
	findings.push(ImportFinding {
		source_path: format!("{source_path}.model_info.mode"),
		status,
		message,
	});
}

/// Aligns endpoint parameters with what LiteLLM sends upstream, once credentials are applied.
/// LiteLLM never forwards the caller's key, while agentgateway forwards the client's
/// Authorization header when a model has no `apiKey`.
fn apply_litellm_endpoint_params(
	source_path: &str,
	global_key: Option<&str>,
	ignored_api_version: bool,
	model: &mut ImportedModel,
	plan: &mut ImportPlan,
) {
	let (provider, params) = match &model.provider {
		ImportedModelProvider::Inline(provider) => (provider.clone(), &mut model.params),
		ImportedModelProvider::Reference(name) => {
			let Some(provider) = plan.providers.iter_mut().find(|p| p.name == *name) else {
				return;
			};
			(provider.provider.clone(), &mut provider.params)
		},
	};
	let mut findings = Vec::new();
	if provider == "openAI" && (params.remove("azureApiVersion").is_some() || ignored_api_version) {
		findings.push((
			"api_version",
			ImportStatus::Exact,
			"LiteLLM does not send api_version to OpenAI endpoints and it was not emitted".to_string(),
		));
	}
	if provider == "ollama"
		&& let Some(Value::String(base_url)) = params.get_mut("baseUrl")
	{
		let base = base_url.trim_end_matches('/').to_string();
		if base.starts_with('$') {
			findings.push((
				"api_base",
				ImportStatus::Manual,
				"LiteLLM calls Ollama's native API under api_base, but agentgateway uses Ollama's OpenAI-compatible API; make sure the referenced URL ends in /v1".to_string(),
			));
		} else if !base.ends_with("/v1") {
			*base_url = format!("{base}/v1");
			findings.push((
				"api_base",
				ImportStatus::Approximate,
				"LiteLLM calls Ollama's native API under api_base, but agentgateway uses Ollama's OpenAI-compatible API, so /v1 was appended to baseUrl".to_string(),
			));
		}
	}
	// LiteLLM treats an empty or null api_key as unset.
	let has_key = params
		.get("apiKey")
		.is_some_and(|key| !key.is_null() && key.as_str() != Some(""));
	if !has_key && matches!(provider.as_str(), "openAI" | "ollama") {
		params.remove("apiKey");
		findings.push(match (provider.as_str(), global_key) {
			("ollama", _) => (
				"api_key",
				ImportStatus::Manual,
				"No api_key is set, so LiteLLM sends no Authorization header unless OLLAMA_API_KEY is set; agentgateway forwards the client's Authorization header upstream unless params.apiKey is set".to_string(),
			),
			(_, Some(setting)) => (
				"api_key",
				ImportStatus::Manual,
				format!(
					"No api_key is set, so LiteLLM uses litellm_settings.{setting}; set params.apiKey manually, otherwise agentgateway forwards the client's Authorization header upstream"
				),
			),
			(_, None) => {
				params.insert("apiKey".to_string(), json!("$OPENAI_API_KEY"));
				(
					"api_key",
					ImportStatus::Approximate,
					"No api_key is set, so LiteLLM uses the OPENAI_API_KEY environment variable; apiKey was set to $OPENAI_API_KEY, which agentgateway requires at startup".to_string(),
				)
			},
		});
	}
	plan.findings.extend(
		findings
			.into_iter()
			.map(|(field, status, message)| ImportFinding {
				source_path: format!("{source_path}.litellm_params.{field}"),
				status,
				message,
			}),
	);
}

/// LiteLLM request parameters emitted as `llm.models[].defaults`. Both gateways apply them only
/// when the client request omits the field.
const LITELLM_REQUEST_DEFAULTS: [&str; 8] = [
	"temperature",
	"max_tokens",
	"max_completion_tokens",
	"top_p",
	"frequency_penalty",
	"presence_penalty",
	"seed",
	"stop",
];

const LITELLM_DROP_PARAMS_GUIDANCE: &str = "LiteLLM parameter dropping has no agentgateway equivalent and was not emitted; agentgateway does not check request parameters, including emitted defaults, against what the upstream model supports";

/// Classifies one LiteLLM request default and returns the value to emit, if any.
fn litellm_request_default(key: &str, value: Value) -> (ImportStatus, &'static str, Option<Value>) {
	let is_env = |value: &Value| {
		value
			.as_str()
			.is_some_and(|value| value.starts_with("os.environ/"))
	};
	// agentgateway expands `$` in configuration, so such text cannot be emitted literally.
	let is_text = |value: &Value| value.as_str().is_some_and(|value| !value.contains('$'));
	let list = value.as_array().map(Vec::as_slice).unwrap_or_default();
	let valid = is_env(&value)
		|| match key {
			"max_tokens" | "max_completion_tokens" => value
				.as_u64()
				.is_some_and(|value| u32::try_from(value).is_ok()),
			"seed" => value.as_i64().is_some(),
			"stop" => is_text(&value) || (value.is_array() && list.iter().all(is_text)),
			_ => value.is_number(),
		};
	let (status, message, emit) = if value.is_null() {
		(
			ImportStatus::Exact,
			"A null LiteLLM request default sets nothing and was not emitted",
			false,
		)
	} else if !valid {
		(
			ImportStatus::Manual,
			"LiteLLM forwards this request default as written, but agentgateway would reject or alter it; it was not emitted",
			false,
		)
	} else if is_env(&value) {
		(
			ImportStatus::Approximate,
			"Mapped to a request default; LiteLLM sends the environment value as a string, while agentgateway substitutes it into the configuration where it takes its YAML type",
			true,
		)
	} else if list.iter().any(is_env) {
		(
			ImportStatus::Approximate,
			"Mapped to a request default with agentgateway environment references; LiteLLM does not resolve os.environ/ references inside a list and sends them as written",
			true,
		)
	} else if matches!(key, "temperature" | "top_p") {
		(ImportStatus::Exact, "Mapped to a request default", true)
	} else {
		(
			ImportStatus::Approximate,
			"Mapped to a request default; agentgateway also adds it to request bodies on endpoints where LiteLLM leaves it out, such as /v1/responses",
			true,
		)
	};
	let value = emit.then(|| normalize_environment_references(value));
	(status, message, value)
}

/// Resolves `router_settings.default_litellm_params`, which LiteLLM (observed on 1.112.2) applies to
/// every deployment ahead of the deployment's own value. A key maps to null when it shadows without
/// being emitted.
fn litellm_router_defaults(
	value: Option<&Value>,
	findings: &mut Vec<ImportFinding>,
) -> Map<String, Value> {
	let source_path = "router_settings.default_litellm_params";
	let mut defaults = Map::new();
	let Some(value) = value else {
		return defaults;
	};
	let Some(params) = value.as_object().filter(|params| !params.is_empty()) else {
		let (status, message) = if value.is_null() || value.is_object() {
			(
				ImportStatus::Exact,
				"An empty default_litellm_params sets nothing",
			)
		} else {
			(
				ImportStatus::Manual,
				"default_litellm_params must be a mapping and was not applied",
			)
		};
		findings.push(ImportFinding {
			source_path: source_path.to_string(),
			status,
			message: message.to_string(),
		});
		return defaults;
	};
	for (key, value) in params {
		let (status, message) = if LITELLM_REQUEST_DEFAULTS.contains(&key.as_str()) {
			let (status, message, emitted) = litellm_request_default(key, value.clone());
			// A null router value sets nothing, so the deployment's own value still applies.
			if !value.is_null() {
				defaults.insert(key.clone(), emitted.unwrap_or(Value::Null));
			}
			(status, message)
		} else {
			(
				ImportStatus::Manual,
				"LiteLLM parameter requires manual review and was not emitted",
			)
		};
		findings.push(ImportFinding {
			source_path: format!("{source_path}.{key}"),
			status,
			message: message.to_string(),
		});
	}
	defaults
}

fn split_provider(model: &str) -> (&str, &str) {
	match model.split_once('/') {
		Some((provider, model)) => (provider, model),
		None => ("openai", model),
	}
}

fn is_supported_model_pattern(pattern: &str) -> bool {
	let wildcard_count = pattern
		.chars()
		.filter(|character| *character == '*')
		.count();
	wildcard_count == 0
		|| (wildcard_count == 1
			&& (pattern == "*" || pattern.starts_with('*') || pattern.ends_with('*')))
}

fn map_provider(provider: &str) -> Option<&'static str> {
	match provider.to_ascii_lowercase().as_str() {
		"openai" | "text-completion-openai" => Some("openAI"),
		"azure" | "azure_ai" => Some("azure"),
		"anthropic" => Some("anthropic"),
		"bedrock" => Some("bedrock"),
		"gemini" => Some("gemini"),
		"vertex_ai" | "vertex_ai_beta" | "vertex" => Some("vertex"),
		"ollama" => Some("ollama"),
		"cohere" => Some("cohere"),
		"huggingface" => Some("huggingface"),
		"groq" => Some("groq"),
		"mistral" => Some("mistral"),
		"openrouter" => Some("openrouter"),
		"together_ai" | "togetherai" => Some("togetherai"),
		"xai" => Some("xai"),
		"deepinfra" => Some("deepinfra"),
		"deepseek" => Some("deepseek"),
		"fireworks_ai" | "fireworks" => Some("fireworks"),
		"perplexity" => Some("perplexity"),
		"nebius" => Some("nebius"),
		"wandb" | "coreweave" => Some("coreweave"),
		_ => None,
	}
}

fn move_litellm_provider_params(source: &mut Map<String, Value>, target: &mut Map<String, Value>) {
	move_string(source, "api_base", target, "baseUrl");
	move_string(source, "base_url", target, "baseUrl");
	move_string(source, "api_version", target, "azureApiVersion");
	move_string(source, "aws_region_name", target, "awsRegion");
	move_string(source, "vertex_project", target, "vertexProject");
	move_string(source, "vertex_location", target, "vertexRegion");
	if let Some(api_key) = source.remove("api_key") {
		target.insert(
			"apiKey".to_string(),
			normalize_environment_references(api_key),
		);
	}
}

/// LiteLLM sends all three to the Azure v1 API.
fn is_azure_v1_version(version: &str) -> bool {
	matches!(version, "v1" | "preview" | "latest")
}

/// LiteLLM reads `base_url` in preference to `api_base`.
fn azure_base_key(params: &Map<String, Value>) -> &'static str {
	if params.contains_key("base_url") {
		"base_url"
	} else {
		"api_base"
	}
}

/// A literal `baseUrl` that the native loader accepts.
fn azure_base_url(params: &Map<String, Value>) -> Option<url::Url> {
	params
		.get("baseUrl")
		.and_then(Value::as_str)
		.and_then(|base_url| url::Url::parse(base_url).ok())
		.filter(|url| {
			url.username().is_empty()
				&& url.password().is_none()
				&& url.query().is_none()
				&& url.fragment().is_none()
		})
}

/// Sets the resource parameters agentgateway requires for an Azure model.
/// Returns false when LiteLLM's upstream URL for the deployment cannot be reproduced.
fn map_azure_endpoint(
	params: &mut Map<String, Value>,
	model_id: &str,
	source_prefix: &str,
	base_key: &str,
	findings: &mut Vec<ImportFinding>,
) -> bool {
	let version = params
		.get("azureApiVersion")
		.and_then(Value::as_str)
		.unwrap_or_default()
		.to_string();
	// LiteLLM reads "none" as no version at all, which agentgateway would send as a dated one.
	if version.eq_ignore_ascii_case("none") {
		return false;
	}
	if !map_azure_resource(params, model_id, source_prefix, base_key, findings) {
		// Both gateways append the same path to the base URL, so it can stay as is: the dated
		// deployments path to any base, the v1 path to a bare host.
		let v1 = is_azure_v1_version(&version);
		let appendable = match params.get("baseUrl").and_then(Value::as_str) {
			Some(base_url) if base_url.starts_with('$') => !v1,
			_ => azure_base_url(params).is_some_and(|url| {
				// LiteLLM sends Cloudflare AI Gateway requests to a path without /openai/deployments.
				url.host_str() != Some("gateway.ai.cloudflare.com")
					&& if v1 {
						url.path() == "/"
					} else {
						!url.path().contains("/openai/deployments")
					}
			}),
		};
		if version.is_empty()
			|| !appendable
			|| split_provider(model_id).0.eq_ignore_ascii_case("azure_ai")
		{
			return false;
		}
		if v1 {
			params.insert("azureApiVersion".to_string(), json!("v1"));
		}
		params.insert("azureResourceName".to_string(), json!("unused"));
		params.insert("azureResourceType".to_string(), json!("openAI"));
		findings.push(ImportFinding {
			source_path: format!("{source_prefix}.{base_key}"),
			status: ImportStatus::Approximate,
			message: format!(
				"Kept {base_key} as baseUrl with a placeholder azureResourceName, which agentgateway ignores while baseUrl is set; the upstream URL matches LiteLLM only when {base_key} is an Azure OpenAI endpoint without a deployment path"
			),
		});
	}
	if version.starts_with('$') {
		findings.push(ImportFinding {
			source_path: format!("{source_prefix}.api_version"),
			status: ImportStatus::Manual,
			message: "LiteLLM api_version is an environment reference; the upstream URL matches LiteLLM only when it resolves to a dated version, because LiteLLM sends v1, preview, latest and none to the v1 API; set azureApiVersion to v1 for those"
				.to_string(),
		});
	}
	true
}

/// LiteLLM sends an Azure API key as `api-key`, except to the v1 API and Foundry projects, where
/// it is a bearer token like agentgateway's `apiKey`.
fn map_azure_api_key(
	params: &mut Map<String, Value>,
	auth: &mut Option<Value>,
	source_prefix: &str,
	findings: &mut Vec<ImportFinding>,
) {
	let version = params.get("azureApiVersion").and_then(Value::as_str);
	if version.is_some_and(is_azure_v1_version)
		|| params.get("azureResourceType") != Some(&json!("openAI"))
	{
		return;
	}
	// An environment reference may resolve to a v1 version, where LiteLLM sends a bearer token.
	let status = match version {
		Some(version) if version.starts_with('$') => ImportStatus::Approximate,
		_ => ImportStatus::Exact,
	};
	let Some(key) = params.shift_remove("apiKey") else {
		return;
	};
	*auth = Some(json!({"key": {"value": key, "location": {"header": {"name": "api-key"}}}}));
	findings.push(ImportFinding {
		source_path: format!("{source_prefix}.api_key"),
		status,
		message: "Mapped api_key to backend auth in the api-key header, where LiteLLM sends it for dated Azure API versions"
			.to_string(),
	});
}

const LITELLM_AZURE_SERVICE_PRINCIPAL_PARAMS: [&str; 3] =
	["tenant_id", "client_id", "client_secret"];
const LITELLM_AZURE_AUTH_PARAMS: [&str; 7] = [
	"azure_ad_token",
	"tenant_id",
	"client_id",
	"client_secret",
	"azure_scope",
	"azure_username",
	"azure_password",
];
const LITELLM_AZURE_AUTH_MAPPED: &str = "Mapped to the model's backend auth";

/// Maps LiteLLM Entra ID parameters to the model's `auth`, in LiteLLM's order of precedence:
/// `api_key`, a service principal, then a static token. LiteLLM fills parameters the model does
/// not set from its credential. Returns `Err` when the deployment authenticates with an identity
/// agentgateway cannot represent, so it must not be emitted.
fn take_litellm_azure_auth(
	source: &mut Map<String, Value>,
	credential: Option<&LiteLlmCredential>,
	has_api_key: bool,
	source_path: &str,
	findings: &mut Vec<ImportFinding>,
) -> Result<Option<Value>, ()> {
	let values = LITELLM_AZURE_AUTH_PARAMS
		.into_iter()
		.filter_map(|key| {
			let (value, path) = match source.remove(key) {
				Some(value) => (value, format!("{source_path}.litellm_params.{key}")),
				None => {
					let credential = credential?;
					let path = format!("{}.credential_values.{key}", credential.source_path);
					(credential.azure_auth.get(key)?.clone(), path)
				},
			};
			Some((key, (normalize_environment_references(value), path)))
		})
		.collect::<IndexMap<_, _>>();
	let text = |key: &str| values.get(key).and_then(|(value, _)| value.as_str());
	let has = |keys: &[&str]| keys.iter().any(|key| values.contains_key(*key));
	let outcome = if has_api_key {
		Ok((None, &[][..], "with api_key"))
	} else if values.values().any(|(value, _)| !value.is_string()) {
		Err((
			ImportStatus::Manual,
			"LiteLLM Azure credential parameters must be strings",
		))
	} else if let [Some(tenant_id), Some(client_id), Some(client_secret)] =
		LITELLM_AZURE_SERVICE_PRINCIPAL_PARAMS.map(text)
	{
		let mut azure = json!({"explicitConfig": {"clientSecret": {
			"tenant_id": tenant_id,
			"client_id": client_id,
			"client_secret": client_secret,
		}}});
		if let Some(scope) = text("azure_scope") {
			azure["scopes"] = json!([scope]);
		}
		Ok((
			Some(json!({"azure": azure})),
			&["tenant_id", "client_id", "client_secret", "azure_scope"][..],
			"with the service principal",
		))
	} else if text("azure_username").is_some() && text("azure_password").is_some() {
		Err((
			ImportStatus::Unsupported,
			"agentgateway has no username and password Azure credential",
		))
	} else if let Some(token) = text("azure_ad_token") {
		if token.starts_with("oidc/") {
			Err((
				ImportStatus::Manual,
				"agentgateway cannot exchange a configured OIDC token for an Entra ID token",
			))
		} else {
			Ok((
				Some(json!({"key": {"value": token}})),
				&["azure_ad_token"][..],
				"with azure_ad_token",
			))
		}
	} else if has(&LITELLM_AZURE_SERVICE_PRINCIPAL_PARAMS) {
		Err((
			ImportStatus::Manual,
			"LiteLLM completes a partial service principal from AZURE_TENANT_ID, AZURE_CLIENT_ID and AZURE_CLIENT_SECRET, which agentgateway cannot combine with configured values",
		))
	} else {
		Ok((None, &[][..], "without an Entra ID token request"))
	};
	let mut report = |path: &str, status, message: String| {
		findings.push(ImportFinding {
			source_path: path.to_string(),
			status,
			message,
		});
	};
	match outcome {
		Ok((auth, mapped, credential)) => {
			for (key, (_, path)) in &values {
				let (status, message) = if mapped.contains(key) {
					(ImportStatus::Exact, LITELLM_AZURE_AUTH_MAPPED.to_string())
				} else {
					let rejected = match *key {
						"azure_ad_token" => ", and rejects the pair on dated API versions",
						_ => "",
					};
					let message = format!(
						"LiteLLM does not use this parameter when it authenticates {credential}{rejected}; it was not emitted"
					);
					(ImportStatus::Manual, message)
				};
				report(path, status, message);
			}
			Ok(auth)
		},
		Err((status, reason)) => {
			for (_, path) in values.values() {
				report(path, status, format!("{reason}; the model was not emitted"));
			}
			Err(())
		},
	}
}

/// Replaces a literal Azure `baseUrl` with the resource it names.
fn map_azure_resource(
	params: &mut Map<String, Value>,
	model_id: &str,
	source_prefix: &str,
	base_key: &str,
	findings: &mut Vec<ImportFinding>,
) -> bool {
	let Some(url) =
		azure_base_url(params).filter(|url| url.scheme() == "https" && url.port().is_none())
	else {
		return false;
	};
	let host = url.host_str().unwrap_or_default();
	let path = url.path().trim_end_matches('/');
	let (provider, model) = split_provider(model_id);
	let version = params.get("azureApiVersion").and_then(Value::as_str);
	let has_version = version.is_some();
	let v1_version = version.is_some_and(is_azure_v1_version);
	let (name, resource_type, project, v1) = if provider.eq_ignore_ascii_case("azure_ai") {
		let model = model.to_ascii_lowercase();
		// LiteLLM serves these models from routes other than the project's OpenAI v1 API,
		// and a wildcard can match them.
		if ["claude", "agents/", "model_router", "model-router", "*"]
			.iter()
			.any(|route| model.contains(route))
		{
			return false;
		}
		let project = path
			.strip_suffix("/openai/v1")
			.unwrap_or(path)
			.strip_prefix("/api/projects/");
		let (Some(name), Some(project)) = (host.strip_suffix(".services.ai.azure.com"), project) else {
			return false;
		};
		(name, "foundry", Some(project), false)
	} else {
		let Some(name) = host.strip_suffix(".openai.azure.com") else {
			return false;
		};
		let v1 = match path {
			"" => v1_version,
			"/openai/v1" if v1_version || !has_version => true,
			_ => return false,
		};
		(name, "openAI", None, v1)
	};
	if name.is_empty()
		|| name.contains('.')
		|| project.is_some_and(|project| project.is_empty() || project.contains('/'))
	{
		return false;
	}
	params.remove("baseUrl");
	params.insert("azureResourceName".to_string(), json!(name));
	params.insert("azureResourceType".to_string(), json!(resource_type));
	if v1 {
		params.insert("azureApiVersion".to_string(), json!("v1"));
	} else if project.is_none() && !has_version {
		findings.push(ImportFinding {
			source_path: format!("{source_prefix}.api_version"),
			status: ImportStatus::Manual,
			message: "LiteLLM api_version is not set, so LiteLLM calls its default dated Azure API while agentgateway calls the v1 API; set azureApiVersion to keep the dated API"
				.to_string(),
		});
	}
	if let Some(project) = project {
		params.insert("azureProjectName".to_string(), json!(project));
	}
	findings.push(ImportFinding {
		source_path: format!("{source_prefix}.{base_key}"),
		status: ImportStatus::Exact,
		message: format!("Mapped Azure endpoint to azureResourceName {name:?}"),
	});
	true
}

/// LiteLLM Bedrock credential parameters and the AWS `auth` field each maps to; empty when
/// agentgateway has no equivalent.
const LITELLM_AWS_AUTH_PARAMS: [(&str, &str); 10] = [
	("aws_access_key_id", "accessKeyId"),
	("aws_secret_access_key", "secretAccessKey"),
	("aws_session_token", "sessionToken"),
	("aws_role_name", "roleArn"),
	("aws_session_name", "sessionName"),
	("aws_external_id", "externalId"),
	("aws_profile_name", ""),
	("aws_web_identity_token", ""),
	("aws_sts_endpoint", ""),
	("aws_session_tags", ""),
];

/// Maps LiteLLM Bedrock credential parameters to the model's AWS `auth`. Returns `Err` when the
/// deployment signs with an identity agentgateway cannot represent, so it must not be emitted.
fn take_litellm_bedrock_auth(
	source: &mut Map<String, Value>,
	source_path: &str,
	findings: &mut Vec<ImportFinding>,
) -> Result<Option<Value>, ()> {
	let mut report = |key: &str, status, message: &str| {
		findings.push(ImportFinding {
			source_path: format!("{source_path}.litellm_params.{key}"),
			status,
			message: message.to_string(),
		});
	};
	let values = LITELLM_AWS_AUTH_PARAMS
		.into_iter()
		.filter_map(|(key, target)| {
			// LiteLLM treats null as unset; it stays in `source` and is reported as unmapped.
			source.get(key).filter(|value| !value.is_null())?;
			let value = normalize_environment_references(source.remove(key)?);
			Some((key, (target, value)))
		})
		.collect::<IndexMap<_, _>>();
	let api_key = source.get("api_key").and_then(Value::as_str);
	if api_key.is_some_and(|key| !key.is_empty()) {
		for key in values.keys() {
			report(
				key,
				ImportStatus::Manual,
				"LiteLLM authenticates with api_key and ignores this AWS parameter; it was not emitted",
			);
		}
		return Ok(None);
	}
	let has = |key: &str| values.contains_key(key);
	let role = has("aws_role_name");
	let session_token = has("aws_session_token");
	let static_keys = has("aws_access_key_id") && has("aws_secret_access_key");
	let any_static = LITELLM_AWS_AUTH_PARAMS[..3].iter().any(|(key, _)| has(key));
	let external_id = values
		.get("aws_external_id")
		.and_then(|(_, id)| id.as_str());
	let non_string = |(target, value): &(&str, Value)| !target.is_empty() && !value.is_string();
	let reason = if values.values().any(non_string) {
		Some("LiteLLM AWS credential parameters must be strings")
	} else if has("aws_profile_name") && !role {
		Some("agentgateway cannot select a named AWS profile for a model")
	} else if has("aws_web_identity_token") {
		Some("agentgateway cannot exchange a configured web identity token")
	} else if role && any_static {
		Some("agentgateway cannot assume a role from explicit AWS credentials")
	} else if role && has("aws_session_tags") {
		Some(
			"AWS session tags are not mapped automatically; add the role and its tags to assumeRole by hand",
		)
	} else if any_static && !static_keys {
		Some("LiteLLM AWS credentials are incomplete and may resolve from the process environment")
	} else if role && external_id.is_some_and(|id| id.starts_with('$')) {
		Some(
			"LiteLLM AWS external ID is an environment reference, which cannot be validated at import time",
		)
	} else if role
		&& external_id.is_some_and(|id| crate::http::auth::aws::validate_external_id(id).is_err())
	{
		Some("LiteLLM AWS external ID is not a value agentgateway accepts")
	} else {
		None
	};
	if let Some(reason) = reason {
		let message = format!("{reason}; the model was not emitted");
		for key in values.keys() {
			report(key, ImportStatus::Manual, &message);
		}
		return Err(());
	}

	let mut auth = Map::new();
	for (key, (target, value)) in values {
		if target.is_empty() || (!role && matches!(key, "aws_session_name" | "aws_external_id")) {
			let message = match key {
				"aws_profile_name" => {
					"LiteLLM ignores the AWS profile when a role is set; it was not emitted"
				},
				_ => {
					"agentgateway has no equivalent for this LiteLLM AWS parameter here; it was not emitted"
				},
			};
			report(key, ImportStatus::Manual, message);
			continue;
		}
		let (status, note) = match key {
			"aws_role_name" => (
				ImportStatus::Approximate,
				"; LiteLLM skips AssumeRole when it already runs as this role",
			),
			"aws_access_key_id" | "aws_secret_access_key" if !session_token => (
				ImportStatus::Approximate,
				"; LiteLLM also sends AWS_SESSION_TOKEN from its environment when it is set",
			),
			_ => (ImportStatus::Exact, ""),
		};
		report(
			key,
			status,
			&format!("Mapped to AWS backend auth {target}{note}"),
		);
		auth.insert(target.to_string(), value);
	}
	if role {
		auth = Map::from_iter([("assumeRole".to_string(), Value::Object(auth))]);
	}
	Ok((!auth.is_empty()).then(|| json!({"aws": auth})))
}

fn take_litellm_extra_headers(
	source: &mut Map<String, Value>,
	source_prefix: &str,
	findings: &mut Vec<ImportFinding>,
) -> LiteLlmExtraHeaders {
	let Some(value) = source.remove("extra_headers") else {
		return LiteLlmExtraHeaders::default();
	};
	let Value::Object(headers) = value else {
		findings.push(ImportFinding {
			source_path: format!("{source_prefix}.extra_headers"),
			status: ImportStatus::Manual,
			message: "LiteLLM extra_headers must be an object of fixed string values and was not emitted"
				.to_string(),
		});
		return LiteLlmExtraHeaders {
			present: true,
			..Default::default()
		};
	};
	if headers.is_empty() {
		return LiteLlmExtraHeaders {
			present: true,
			values: IndexMap::new(),
			exact_findings: vec![ImportFinding {
				source_path: format!("{source_prefix}.extra_headers"),
				status: ImportStatus::Exact,
				message: "Consumed empty LiteLLM extra_headers".to_string(),
			}],
		};
	}

	let mut parsed = Vec::new();
	let mut names = IndexMap::<String, Vec<usize>>::new();
	for (name, value) in headers {
		let source_path = format!("{source_prefix}.extra_headers.{name}");
		let Ok(header_name) = ::http::HeaderName::from_bytes(name.as_bytes()) else {
			findings.push(ImportFinding {
				source_path,
				status: ImportStatus::Manual,
				message: "LiteLLM extra header name is not a valid HTTP header name and was not emitted"
					.to_string(),
			});
			continue;
		};
		let Value::String(value) = normalize_environment_references(value) else {
			findings.push(ImportFinding {
				source_path,
				status: ImportStatus::Manual,
				message: "LiteLLM extra header value must be a string and was not emitted".to_string(),
			});
			continue;
		};
		if value.parse::<::http::HeaderValue>().is_err() {
			findings.push(ImportFinding {
				source_path,
				status: ImportStatus::Manual,
				message: "LiteLLM extra header value is not a valid HTTP header value and was not emitted"
					.to_string(),
			});
			continue;
		}
		let normalized_name = header_name.as_str().to_string();
		let index = parsed.len();
		names
			.entry(normalized_name.clone())
			.or_default()
			.push(index);
		parsed.push((source_path, normalized_name, value));
	}

	let mut result = IndexMap::new();
	let mut exact_findings = Vec::new();
	for indexes in names.values() {
		let first_value = &parsed[indexes[0]].2;
		let conflicting = indexes
			.iter()
			.skip(1)
			.any(|index| parsed[*index].2 != *first_value);
		for index in indexes {
			let (source_path, name, value) = &parsed[*index];
			if conflicting {
				findings.push(ImportFinding {
					source_path: source_path.clone(),
					status: ImportStatus::Manual,
					message: format!(
						"Conflicting case-insensitive values for LiteLLM header {name:?} were not emitted"
					),
				});
			} else {
				result.insert(name.clone(), value.clone());
				exact_findings.push(ImportFinding {
					source_path: source_path.clone(),
					status: ImportStatus::Exact,
					message: format!("Mapped fixed upstream header {name:?}"),
				});
			}
		}
	}
	LiteLlmExtraHeaders {
		present: true,
		values: result,
		exact_findings,
	}
}

fn take_litellm_organization(
	source: &mut Map<String, Value>,
	source_path: &str,
	findings: &mut Vec<ImportFinding>,
) -> LiteLlmOrganization {
	let Some(value) = source.remove("organization") else {
		return LiteLlmOrganization::default();
	};
	let Value::String(value) = normalize_environment_references(value) else {
		findings.push(ImportFinding {
			source_path: source_path.to_string(),
			status: ImportStatus::Manual,
			message: "LiteLLM organization must be a string and was not emitted".to_string(),
		});
		return LiteLlmOrganization {
			present: true,
			value: None,
		};
	};
	if value.is_empty() {
		findings.push(ImportFinding {
			source_path: source_path.to_string(),
			status: ImportStatus::Manual,
			message:
				"Empty LiteLLM organization may resolve from process-level defaults and was not emitted"
					.to_string(),
		});
		return LiteLlmOrganization {
			present: true,
			value: None,
		};
	};
	if value.parse::<::http::HeaderValue>().is_err() {
		findings.push(ImportFinding {
			source_path: source_path.to_string(),
			status: ImportStatus::Manual,
			message: "LiteLLM organization is not a valid HTTP header value and was not emitted"
				.to_string(),
		});
		return LiteLlmOrganization {
			present: true,
			value: None,
		};
	}
	LiteLlmOrganization {
		present: true,
		value: Some(value),
	}
}

fn request_headers_for_provider(
	provider: &str,
	organization: Option<&str>,
	extra_headers: &IndexMap<String, String>,
	source_path: &str,
	findings: &mut Vec<ImportFinding>,
) -> IndexMap<String, String> {
	if organization.is_some() {
		if provider == "openAI" {
			findings.push(ImportFinding {
				source_path: source_path.to_string(),
				status: ImportStatus::Exact,
				message: "Mapped OpenAI organization to the upstream OpenAI-Organization header"
					.to_string(),
			});
		} else {
			findings.push(ImportFinding {
				source_path: source_path.to_string(),
				status: ImportStatus::Manual,
				message: format!(
					"LiteLLM organization was not emitted because provider {provider:?} is not OpenAI"
				),
			});
		}
	}
	build_request_headers(provider, organization, extra_headers)
}

fn build_request_headers(
	provider: &str,
	organization: Option<&str>,
	extra_headers: &IndexMap<String, String>,
) -> IndexMap<String, String> {
	let mut headers = IndexMap::new();
	if provider == "openAI"
		&& let Some(organization) = organization
	{
		headers.insert("openai-organization".to_string(), organization.to_string());
	}
	// OpenAI applies per-request extra headers after its organization default, so a
	// fixed OpenAI-Organization entry in extra_headers intentionally wins here.
	for (name, value) in extra_headers {
		headers.insert(name.clone(), value.clone());
	}
	headers
}

fn move_string(
	source: &mut Map<String, Value>,
	from: &str,
	target: &mut Map<String, Value>,
	to: &str,
) {
	if let Some(value) = source.remove(from) {
		target.insert(to.to_string(), normalize_environment_references(value));
	}
}

fn normalize_environment_references(value: Value) -> Value {
	match value {
		Value::String(value) => match value.strip_prefix("os.environ/") {
			Some(environment) => json!(format!("${environment}")),
			None => json!(value),
		},
		// LiteLLM resolves references in mappings, including those nested in lists, but not in
		// string items of a list.
		Value::Array(values) => Value::Array(
			values
				.into_iter()
				.map(|value| match value {
					Value::String(_) => value,
					value => normalize_environment_references(value),
				})
				.collect(),
		),
		Value::Object(values) => Value::Object(
			values
				.into_iter()
				.map(|(key, value)| (key, normalize_environment_references(value)))
				.collect(),
		),
		value => value,
	}
}

/// The LiteLLM secret manager that serves `os.environ/` references ahead of the process environment.
struct LiteLlmSecretManager {
	system: String,
	hosted_keys: Option<Vec<String>>,
}

fn litellm_secret_manager(general_settings: &Map<String, Value>) -> Option<LiteLlmSecretManager> {
	// LiteLLM enables Azure Key Vault unless the flag is false, and Google KMS only when it is truthy.
	let enabled = |flag: &str, truthy: bool| {
		general_settings.get(flag).is_some_and(|value| match value {
			Value::Bool(value) => *value,
			_ if !truthy => true,
			Value::Null => false,
			Value::Number(value) => value.as_f64() != Some(0.0),
			Value::String(value) => !value.is_empty(),
			Value::Array(value) => !value.is_empty(),
			Value::Object(value) => !value.is_empty(),
		})
	};
	let system = match general_settings.get("key_management_system") {
		Some(Value::String(system)) => system.clone(),
		_ if enabled("use_azure_key_vault", false) => "azure_key_vault".to_string(),
		_ if enabled("use_google_kms", true) => "google_kms".to_string(),
		_ => return None,
	};
	let settings = general_settings.get("key_management_settings");
	let setting = |key: &str| settings.and_then(|settings| settings.get(key));
	if setting("access_mode").and_then(Value::as_str) == Some("write_only") {
		return None;
	}
	let hosted_keys = setting("hosted_keys")
		.and_then(Value::as_array)
		.map(|keys| {
			keys
				.iter()
				.filter_map(Value::as_str)
				.map(str::to_string)
				.collect()
		});
	Some(LiteLlmSecretManager {
		system,
		hosted_keys,
	})
}

/// Reports `os.environ/` references that a `$NAME` environment reference does not reproduce.
/// Secret values are never resolved.
fn review_litellm_secret_references(
	values: &mut Map<String, Value>,
	prefix: &str,
	secret_manager: Option<&LiteLlmSecretManager>,
	findings: &mut Vec<ImportFinding>,
) {
	for (key, value) in values.iter_mut() {
		let source_path = format!("{prefix}.{key}");
		let reference = match value {
			Value::Object(nested) => {
				review_litellm_secret_references(nested, &source_path, secret_manager, findings);
				continue;
			},
			// LiteLLM resolves references in mappings that are items of a list, not in other items.
			Value::Array(items) => {
				for (index, item) in items.iter_mut().enumerate() {
					if let Value::Object(nested) = item {
						let source_path = format!("{source_path}[{index}]");
						review_litellm_secret_references(nested, &source_path, secret_manager, findings);
					}
				}
				continue;
			},
			Value::String(reference) => reference,
			_ => continue,
		};
		let Some(name) = reference.strip_prefix("os.environ/") else {
			continue;
		};
		let variable = name
			.chars()
			.map(|c| {
				if c.is_alphanumeric() || c == '_' {
					c
				} else {
					'_'
				}
			})
			.collect::<String>();
		let secret_manager = secret_manager.filter(|secret_manager| {
			secret_manager
				.hosted_keys
				.as_ref()
				.is_none_or(|keys| keys.iter().any(|key| key == name))
		});
		let message = match secret_manager {
			_ if variable != name => format!(
				"LiteLLM secret reference {name:?} is not a valid environment variable name; agentgateway can only reference it as ${variable}, which must be set to the secret"
			),
			Some(secret_manager)
				if matches!(secret_manager.system.as_str(), "google_kms" | "aws_kms") =>
			{
				format!(
					"LiteLLM decrypts environment variable {name:?} with {:?}; agentgateway uses ${name} as written, so it must hold the plaintext secret",
					secret_manager.system
				)
			},
			Some(secret_manager) => format!(
				"LiteLLM can read {name:?} from secret manager {:?} before the process environment; agentgateway resolves ${name} from its process environment only, so supply the secret there",
				secret_manager.system
			),
			None => continue,
		};
		findings.push(ImportFinding {
			source_path,
			status: ImportStatus::Manual,
			message,
		});
		// An unset variable fails the agentgateway load, so the renamed reference cannot go unnoticed.
		*reference = format!("os.environ/{variable}");
	}
}

fn report_unmapped_fields(
	findings: &mut Vec<ImportFinding>,
	prefix: &str,
	values: &Map<String, Value>,
	status: ImportStatus,
	message: &str,
) {
	for key in values.keys() {
		let separator = if prefix.is_empty() { "" } else { "." };
		findings.push(ImportFinding {
			source_path: format!("{prefix}{separator}{key}"),
			status,
			message: message.to_string(),
		});
	}
}

fn apply_fallbacks(value: &Value, source_path: &str, plan: &mut ImportPlan) {
	let Some(entries) = value.as_array() else {
		plan.findings.push(ImportFinding {
			source_path: source_path.to_string(),
			status: ImportStatus::Unsupported,
			message: "Fallbacks must be a list of model mappings".to_string(),
		});
		return;
	};
	for (index, entry) in entries.iter().enumerate() {
		let Some(entry) = entry.as_object() else {
			plan.findings.push(ImportFinding {
				source_path: format!("{source_path}[{index}]"),
				status: ImportStatus::Unsupported,
				message: "Fallback entry must be a model mapping and was not emitted".to_string(),
			});
			continue;
		};
		for (source, fallback_names) in entry {
			if !plan.routes.contains_key(source) {
				plan.findings.push(ImportFinding {
					source_path: source_path.to_string(),
					status: ImportStatus::Manual,
					message: format!("Fallback source model {source:?} was not imported"),
				});
				continue;
			}
			let Some(fallback_names) = fallback_names.as_array() else {
				plan.findings.push(ImportFinding {
					source_path: format!("{source_path}[{index}].{source}"),
					status: ImportStatus::Unsupported,
					message: "Fallback targets must be a list and were not emitted".to_string(),
				});
				continue;
			};
			let mut seen = HashSet::new();
			let mut resolved_groups = Vec::new();
			for fallback_name in fallback_names.iter().filter_map(Value::as_str) {
				if !seen.insert(fallback_name) {
					continue;
				}
				if let Some(fallback) = plan.routes.get(fallback_name) {
					resolved_groups.push(fallback.targets.clone());
				} else {
					plan.findings.push(ImportFinding {
						source_path: source_path.to_string(),
						status: ImportStatus::Manual,
						message: format!("Fallback target model {fallback_name:?} was not imported"),
					});
				}
			}
			plan
				.routes
				.get_mut(source)
				.expect("source route checked above")
				.fallback_groups
				.extend(resolved_groups);
		}
	}
	plan.findings.push(ImportFinding {
		source_path: source_path.to_string(),
		status: ImportStatus::Approximate,
		message: "Mapped ordinary LiteLLM fallbacks to agentgateway priority-based failover"
			.to_string(),
	});
}

fn apply_default_fallbacks(
	value: &Value,
	source_path: &str,
	explicit_fallbacks: Option<&Value>,
	max_fallbacks: usize,
	plan: &mut ImportPlan,
) {
	let Some(entries) = value.as_array() else {
		plan.findings.push(ImportFinding {
			source_path: source_path.to_string(),
			status: ImportStatus::Unsupported,
			message: "Default fallbacks must be a list of model names".to_string(),
		});
		return;
	};
	if entries.is_empty() {
		plan.findings.push(ImportFinding {
			source_path: source_path.to_string(),
			status: ImportStatus::Exact,
			message: "default_fallbacks is empty; no routes changed".to_string(),
		});
		return;
	}

	let mut seen = HashSet::new();
	let mut defaults: Vec<String> = Vec::new();
	let mut default_names: Vec<&str> = Vec::new();
	for entry in entries {
		let Some(name) = entry.as_str() else {
			plan.findings.push(ImportFinding {
				source_path: source_path.to_string(),
				status: ImportStatus::Manual,
				message: "Default fallback entry must be a string and was not emitted".to_string(),
			});
			continue;
		};
		if !seen.insert(name) {
			continue;
		}
		default_names.push(name);
		if plan.routes.contains_key(name) {
			defaults.push(name.to_string());
		} else {
			plan.findings.push(ImportFinding {
				source_path: source_path.to_string(),
				status: ImportStatus::Manual,
				message: format!("Default fallback target model {name:?} was not imported"),
			});
		}
	}

	if max_fallbacks == 0 {
		// Fallbacks are already disabled at the call site; only the unknown-model re-assign survives,
		// because LiteLLM resolves that during deployment lookup rather than in run_async_fallback.
		if let Some(first) = defaults.first()
			&& !plan.routes.contains_key("*")
		{
			plan.findings.push(ImportFinding {
				source_path: source_path.to_string(),
				status: ImportStatus::Manual,
				message: format!(
					"LiteLLM serves unknown model names via the first default fallback {first:?}; agentgateway returns 404 for unmatched model names because wildcard matching applies only to concrete llm.models entries; add a \"*\" model manually if unknown names must be served"
				),
			});
		}
		return;
	}

	let mut explicit: IndexMap<&str, Vec<&str>> = IndexMap::new();
	for entry in explicit_fallbacks
		.and_then(Value::as_array)
		.into_iter()
		.flatten()
		.filter_map(Value::as_object)
	{
		for (source, targets) in entry {
			let Some(targets) = targets.as_array() else {
				continue;
			};
			explicit
				.entry(source.as_str())
				.or_insert_with(|| targets.iter().filter_map(Value::as_str).collect());
		}
	}

	let mut wildcard_routes: Vec<String> = Vec::new();
	let mut updates: Vec<(String, Vec<Vec<String>>)> = Vec::new();
	for (route_name, route) in &plan.routes {
		if route_name.contains('*') {
			if !defaults.is_empty() {
				wildcard_routes.push(route_name.clone());
			}
			continue;
		}
		let mut chain: Vec<&str> = Vec::new();
		let mut visited: HashSet<&str> = HashSet::from([route_name.as_str()]);
		extend_fallback_chain(
			route_name,
			0,
			&explicit,
			&default_names,
			&plan.routes,
			max_fallbacks,
			&mut visited,
			&mut chain,
		);
		let mut reached: HashSet<&str> = route.targets.iter().map(String::as_str).collect();
		let mut groups: Vec<Vec<String>> = Vec::new();
		for hop in chain {
			let group: Vec<String> = plan.routes[hop]
				.targets
				.iter()
				.filter(|target| reached.insert(target.as_str()))
				.cloned()
				.collect();
			if !group.is_empty() {
				groups.push(group);
			}
		}
		if groups != route.fallback_groups {
			updates.push((route_name.clone(), groups));
		}
	}

	let changed = !updates.is_empty();
	for (route_name, groups) in updates {
		plan
			.routes
			.get_mut(&route_name)
			.expect("route name taken from plan.routes")
			.fallback_groups = groups;
	}

	for route_name in wildcard_routes {
		plan.findings.push(ImportFinding {
			source_path: source_path.to_string(),
			status: ImportStatus::Manual,
			message: format!(
				"Default fallbacks cannot be attached to wildcard model {route_name:?}: failover requires a virtual model and virtual model names match exactly; configure failover for requests served by this wildcard manually"
			),
		});
	}
	plan.findings.push(if changed {
		ImportFinding {
			source_path: source_path.to_string(),
			status: ImportStatus::Approximate,
			message:
				"Flattened LiteLLM fallback recursion (per-hop explicit fallbacks, default_fallbacks at hops without one, attempted models skipped) into static priority-ordered failover targets"
					.to_string(),
		}
	} else {
		ImportFinding {
			source_path: source_path.to_string(),
			status: ImportStatus::Exact,
			message:
				"default_fallbacks changed no routes; every chain already matches the explicit fallbacks or self-exclusion removed every candidate"
					.to_string(),
		}
	});
	if let Some(first) = defaults.first()
		&& !plan.routes.contains_key("*")
	{
		plan.findings.push(ImportFinding {
			source_path: source_path.to_string(),
			status: ImportStatus::Manual,
			message: format!(
				"LiteLLM serves unknown model names via the first default fallback {first:?}; agentgateway returns 404 for unmatched model names because wildcard matching applies only to concrete llm.models entries; add a \"*\" model manually if unknown names must be served"
			),
		});
	}
}

/// Walks the LiteLLM fallback graph depth-first in attempt order, appending every model group that
/// would be tried after `node` fails.
///
/// Mirrors `run_async_fallback`: the budget check happens once per frame on entry, and `depth`
/// increments per attempted sibling within a frame and is inherited by that sibling's own frame, so
/// earlier siblings' attempts consume the descent budget of later siblings rather than capping the
/// sibling list itself. Children that were never imported consume a depth slot and visitation like
/// any attempted sibling, because LiteLLM attempts and fails them, but they are not emitted and
/// their own fallback entries are not walked.
#[allow(clippy::too_many_arguments)]
fn extend_fallback_chain<'a>(
	node: &'a str,
	depth: usize,
	explicit: &IndexMap<&'a str, Vec<&'a str>>,
	defaults: &[&'a str],
	routes: &'a IndexMap<String, ImportedRoute>,
	max_fallbacks: usize,
	visited: &mut HashSet<&'a str>,
	chain: &mut Vec<&'a str>,
) {
	if depth >= max_fallbacks {
		return;
	}
	let mut depth = depth;
	let children = explicit.get(node).map(Vec::as_slice).unwrap_or(defaults);
	for child in children.iter().copied() {
		if !visited.insert(child) {
			continue;
		}
		depth += 1;
		if !routes.contains_key(child) {
			continue;
		}
		chain.push(child);
		extend_fallback_chain(
			child,
			depth,
			explicit,
			defaults,
			routes,
			max_fallbacks,
			visited,
			chain,
		);
	}
}

fn apply_model_group_aliases(value: &Value, plan: &mut ImportPlan) {
	let source_path = "router_settings.model_group_alias";
	let Some(entries) = value.as_object() else {
		plan.findings.push(ImportFinding {
			source_path: source_path.to_string(),
			status: ImportStatus::Unsupported,
			message: "Model group aliases must be a mapping".to_string(),
		});
		return;
	};
	let mut aliases = IndexMap::new();
	let mut hidden = HashSet::new();
	for (alias, value) in entries {
		let alias_path = format!("{source_path}.{alias}");
		match value {
			Value::String(target) if !target.is_empty() => {
				aliases.insert(alias.clone(), target.clone());
			},
			Value::String(_) => plan.findings.push(ImportFinding {
				source_path: alias_path,
				status: ImportStatus::Unsupported,
				message: "Model group alias target must be a non-empty string and was not emitted"
					.to_string(),
			}),
			Value::Object(fields) => {
				for field in fields.keys() {
					if matches!(field.as_str(), "model" | "hidden") {
						continue;
					}
					plan.findings.push(ImportFinding {
						source_path: format!("{alias_path}.{field}"),
						status: ImportStatus::Manual,
						message: "Unrecognized LiteLLM model group alias field was not emitted".to_string(),
					});
				}
				let target = match fields.get("model") {
					Some(Value::String(target)) if !target.is_empty() => Some(target.clone()),
					_ => {
						plan.findings.push(ImportFinding {
							source_path: format!("{alias_path}.model"),
							status: ImportStatus::Unsupported,
							message: "Model group alias model must be a non-empty string and was not emitted"
								.to_string(),
						});
						None
					},
				};
				let skip = match fields.get("hidden") {
					None | Some(Value::Bool(false)) => false,
					Some(Value::Bool(true)) => {
						plan.findings.push(ImportFinding {
							source_path: format!("{alias_path}.hidden"),
							status: ImportStatus::Manual,
							message: "Hidden LiteLLM model group alias requires manual handling until virtual models can be omitted from discovery"
								.to_string(),
						});
						true
					},
					Some(_) => {
						plan.findings.push(ImportFinding {
							source_path: format!("{alias_path}.hidden"),
							status: ImportStatus::Manual,
							message: "Model group alias hidden must be a boolean and the alias was not emitted"
								.to_string(),
						});
						true
					},
				};
				if let Some(target) = target {
					aliases.insert(alias.clone(), target);
					if skip {
						hidden.insert(alias.clone());
					}
				}
			},
			_ => plan.findings.push(ImportFinding {
				source_path: alias_path,
				status: ImportStatus::Unsupported,
				message: "Model group alias must be a string or object and was not emitted".to_string(),
			}),
		}
	}

	for (alias, target) in &aliases {
		if hidden.contains(alias) {
			continue;
		}
		let alias_path = format!("{source_path}.{alias}");
		if !plan.routes.contains_key(target) {
			let (status, message) = if aliases.contains_key(target) {
				(
					ImportStatus::Unsupported,
					"Model group alias chains are not supported and the alias was not emitted".to_string(),
				)
			} else {
				(
					ImportStatus::Manual,
					format!("Model group alias target {target:?} was not imported"),
				)
			};
			plan.findings.push(ImportFinding {
				source_path: alias_path,
				status,
				message,
			});
			continue;
		}
		if plan.routes.contains_key(alias) {
			if alias == target {
				plan.findings.push(ImportFinding {
					source_path: alias_path,
					status: ImportStatus::Exact,
					message: format!(
						"Model group alias {alias:?} already names this model group and was not duplicated"
					),
				});
			} else {
				plan.findings.push(ImportFinding {
					source_path: alias_path,
					status: ImportStatus::Unsupported,
					message: format!(
						"Model group alias {alias:?} conflicts with an imported model group and was not emitted"
					),
				});
			}
			continue;
		}
		plan.aliases.insert(alias.clone(), target.clone());
		plan.findings.push(ImportFinding {
			source_path: alias_path,
			status: ImportStatus::Exact,
			message: format!("Mapped LiteLLM model group alias to imported model group {target:?}"),
		});
	}
}

fn sanitize_name(name: &str) -> String {
	let sanitized = name
		.chars()
		.map(|character| {
			if character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.') {
				character
			} else {
				'-'
			}
		})
		.collect::<String>();
	if sanitized.is_empty() {
		"model".to_string()
	} else {
		sanitized
	}
}

fn imported_model_name(source: &str, public_name: &str, deployment: usize) -> String {
	format!(
		"imported/{}/{}/{}",
		sanitize_name(source),
		sanitize_name(public_name),
		deployment
	)
}

fn unique_imported_provider_name(
	source: &str,
	credential: &str,
	providers: &[ImportedProvider],
) -> String {
	let base = format!(
		"imported/{}/{}",
		sanitize_name(source),
		sanitize_name(credential)
	);
	if !providers.iter().any(|candidate| candidate.name == base) {
		return base;
	}
	for suffix in 2.. {
		let candidate = format!("{base}/{suffix}");
		if !providers.iter().any(|provider| provider.name == candidate) {
			return candidate;
		}
	}
	unreachable!()
}

#[cfg(test)]
#[path = "tests/import/cache.rs"]
mod cache_tests;

#[cfg(test)]
mod tests {
	use std::fs;
	use std::path::{Path, PathBuf};

	use super::*;

	fn fixture_path(name: &str) -> PathBuf {
		Path::new("src/tests/import/litellm").join(format!("{name}.yaml"))
	}

	fn assert_litellm_golden(name: &str) {
		let input_path = fixture_path(name);
		let input = fs::read_to_string(&input_path)
			.unwrap_or_else(|error| panic!("{}: {error}", input_path.display()));
		let result = import_config("litellm", &input)
			.unwrap_or_else(|error| panic!("{}: {error}", input_path.display()));

		insta::with_settings!({
			description => input_path.to_string_lossy().to_string(),
			omit_expression => true,
			prepend_module_to_snapshot => false,
			snapshot_path => "tests/import/litellm",
		}, {
			insta::assert_yaml_snapshot!(name, result);
		});
	}

	#[test]
	fn imports_litellm_models_load_balancing_and_fallbacks() {
		assert_litellm_golden("load-balancing-fallbacks");
	}

	#[test]
	fn imports_litellm_model_group_aliases() {
		assert_litellm_golden("model-group-alias");
	}

	#[test]
	fn reports_litellm_model_modes_against_served_endpoints() {
		assert_litellm_golden("model-modes");
	}

	#[test]
	fn reports_unsupported_provider_without_emitting_invalid_route() {
		assert_litellm_golden("unsupported-provider");
	}

	#[test]
	fn reports_unmapped_top_level_and_model_fields() {
		assert_litellm_golden("unmapped-fields");
	}

	#[test]
	fn normalizes_environment_references_in_all_mapped_values() {
		assert_litellm_golden("environment-references");
	}

	#[test]
	fn reports_secret_manager_references_without_resolving_them() {
		assert_litellm_golden("secret-manager-references");
	}

	#[test]
	fn limits_secret_manager_findings_to_hosted_keys() {
		assert_litellm_golden("secret-manager-hosted-keys");
	}

	#[test]
	fn keeps_environment_references_for_write_only_secret_manager() {
		assert_litellm_golden("secret-manager-write-only");
	}

	#[test]
	fn reports_secret_manager_references_in_mappings_nested_in_lists() {
		assert_litellm_golden("secret-manager-list-mappings");
	}

	#[test]
	fn ignores_falsy_google_kms_flag() {
		assert_litellm_golden("secret-manager-google-kms-disabled");
		for (flag, enabled) in [
			(json!(null), false),
			(json!(false), false),
			(json!(0), false),
			(json!(""), false),
			(json!(true), true),
			(json!(1), true),
			(json!("false"), true),
		] {
			let general_settings = json!({ "use_google_kms": flag });
			let secret_manager = litellm_secret_manager(
				general_settings
					.as_object()
					.expect("general settings object"),
			);
			assert_eq!(secret_manager.is_some(), enabled, "{general_settings}");
		}
	}

	#[test]
	fn does_not_apply_capacity_weights_to_incompatible_routing() {
		assert_litellm_golden("incompatible-routing");
	}

	#[test]
	fn imports_safe_wildcard_models_and_reports_unsupported_patterns() {
		assert_litellm_golden("wildcard-model");
	}

	#[test]
	fn reports_litellm_observability_settings_with_migration_guidance() {
		assert_litellm_golden("observability-settings");
	}

	#[test]
	fn reports_each_litellm_callback_by_integration() {
		let result = import_config(
			"litellm",
			r#"
model_list:
- model_name: chat
  litellm_params:
    model: openai/gpt-4o
litellm_settings:
  callbacks: [otel, prometheus, custom_callbacks.handler, 7]
  success_callback: langfuse
  failure_callback: []
"#,
		)
		.unwrap();
		for (source_path, status, guidance) in [
			(
				"litellm_settings.callbacks[0]",
				ImportStatus::Manual,
				"frontendPolicies.tracing",
			),
			(
				"litellm_settings.callbacks[1]",
				ImportStatus::Manual,
				"/metrics",
			),
			(
				"litellm_settings.callbacks[2]",
				ImportStatus::Unsupported,
				"does not run LiteLLM callbacks",
			),
			(
				"litellm_settings.callbacks[3]",
				ImportStatus::Manual,
				"callback name",
			),
			(
				"litellm_settings.success_callback",
				ImportStatus::Manual,
				"list of callback names",
			),
			(
				"litellm_settings.failure_callback",
				ImportStatus::Manual,
				"list of callback names",
			),
		] {
			assert_eq!(find_status(&result, source_path), status, "{source_path}");
			assert!(
				result
					.findings
					.iter()
					.any(|finding| finding.source_path == source_path && finding.message.contains(guidance)),
				"{source_path} does not mention {guidance:?}"
			);
		}
	}

	#[test]
	fn reports_a_string_litellm_callbacks_value_as_a_custom_callback() {
		let result = import_config(
			"litellm",
			"model_list:\n- model_name: chat\n  litellm_params:\n    model: openai/gpt-4o\nlitellm_settings:\n  callbacks: custom_callbacks.handler\n",
		)
		.unwrap();
		assert_eq!(
			find_status(&result, "litellm_settings.callbacks"),
			ImportStatus::Unsupported
		);
	}

	#[test]
	fn reports_litellm_database_settings_without_reusing_them() {
		assert_litellm_golden("database-settings");
	}

	#[test]
	fn classifies_litellm_operational_settings() {
		assert_litellm_golden("operational-settings");
	}

	#[test]
	fn classifies_every_litellm_operational_setting_in_its_own_section() {
		let general = [
			"database_connection_pool_limit",
			"database_connection_timeout",
			"database_connection_pool_timeout",
			"database_connect_timeout",
			"database_socket_timeout",
			"database_max_idle_connection_lifetime",
			"database_extra_connection_params",
			"database_disable_prepared_statements",
			"max_in_flight_requests_per_worker",
			"max_queued_requests_per_worker",
			"admission_queue_timeout_seconds",
			"ui_access_mode",
			"store_model_in_db",
			"supported_db_objects",
			"proxy_config_reload_interval_seconds",
		];
		let environment = [
			"HOST",
			"PORT",
			"SSL_KEYFILE_PATH",
			"SSL_CERTFILE_PATH",
			"NUM_WORKERS",
			"KEEPALIVE_TIMEOUT",
			"LIMIT_CONCURRENCY",
			"MAX_REQUEST_HEADER_SIZE",
			"MAX_REQUESTS_BEFORE_RESTART",
			"MAX_REQUESTS_BEFORE_RESTART_JITTER",
			"TIMEOUT_WORKER_HEALTHCHECK",
		];
		for setting in general {
			assert!(litellm_operational_guidance("general_settings", setting).is_some());
			assert!(litellm_operational_guidance("environment_variables", setting).is_none());
		}
		for setting in environment {
			assert!(litellm_operational_guidance("environment_variables", setting).is_some());
			assert!(litellm_operational_guidance("general_settings", setting).is_none());
		}
	}

	#[test]
	fn reports_litellm_cache_settings_without_reusing_them() {
		assert_litellm_golden("cache-settings");
	}

	#[test]
	fn imports_reusable_litellm_credentials() {
		assert_litellm_golden("centralized-credentials");
	}

	#[test]
	fn imports_openai_organizations_and_fixed_upstream_headers() {
		assert_litellm_golden("openai-compatible-headers");
	}

	#[test]
	fn reports_invalid_or_ambiguous_upstream_headers() {
		assert_litellm_golden("invalid-upstream-headers");
	}

	#[test]
	fn imports_bedrock_static_and_assumed_role_credentials() {
		assert_litellm_golden("bedrock-credentials");
	}

	#[test]
	fn does_not_emit_bedrock_models_with_unrepresentable_credentials() {
		assert_litellm_golden("bedrock-unrepresentable-credentials");
	}

	#[test]
	fn does_not_emit_bedrock_models_with_environment_credential_fallbacks() {
		assert_litellm_golden("bedrock-environment-credentials");
	}

	#[test]
	fn reports_credential_conflicts_without_dropping_model_overrides() {
		assert_litellm_golden("credential-conflicts");
	}

	#[test]
	fn keeps_routing_for_a_single_model_with_fallbacks() {
		assert_litellm_golden("single-model-fallback");
	}

	#[test]
	fn reports_litellm_prompt_templates_and_tokenizers_without_emitting_them() {
		assert_litellm_golden("prompt-templates");
	}

	#[test]
	fn maps_litellm_cooldown_settings_to_model_health_eviction() {
		assert_litellm_golden("cooldown-eviction");
	}

	#[test]
	fn maps_azure_endpoints_to_resource_parameters() {
		assert_litellm_golden("azure-endpoints");
	}

	#[test]
	fn maps_azure_authentication() {
		assert_litellm_golden("azure-auth");
	}

	#[test]
	fn sends_azure_api_keys_as_litellm_does_and_drops_unrepresentable_identities() {
		let input = fs::read_to_string(fixture_path("azure-auth")).expect("fixture");
		let result = import_config("litellm", &input).expect("import");
		let model = |name: &str| {
			imported_models(&result)
				.iter()
				.find(|model| model["name"] == name)
		};
		let dated = model("key-dated").expect("key-dated emitted");
		assert_eq!(
			dated["auth"],
			json!({"key": {"value": "$AZURE_EAST_KEY", "location": {"header": {"name": "api-key"}}}})
		);
		assert!(dated["params"].get("apiKey").is_none());
		assert_eq!(
			model("key-v1").expect("key-v1 emitted")["params"]["apiKey"],
			"$AZURE_EAST_KEY"
		);
		assert_eq!(
			model("sp-dated").expect("sp-dated emitted")["auth"]["azure"]["explicitConfig"]["clientSecret"],
			json!({
				"tenant_id": "11111111-1111-1111-1111-111111111111",
				"client_id": "sp-dated-client",
				"client_secret": "$AZURE_CLIENT_SECRET",
			})
		);
		for name in [
			"sp-partial",
			"oidc-dated",
			"userpass-dated",
			"non-string",
			"sp-missing-base",
			"token-credential-missing-base",
			"partial-credential",
		] {
			assert!(model(name).is_none(), "{name} must not be emitted");
		}
		// LiteLLM fills what a model leaves unset from its credential.
		for (name, client_id) in [
			("sp-credential", "credential-client"),
			("sp-credential-client", "model-client"),
			("partial-credential-secret", "partial-client"),
		] {
			assert_eq!(
				model(name).expect(name)["auth"]["azure"]["explicitConfig"]["clientSecret"]["client_id"],
				client_id
			);
		}
		assert_eq!(
			model("token-credential").expect("token-credential emitted")["auth"],
			json!({"key": {"value": "$AZURE_AD_TOKEN"}})
		);
		assert_eq!(
			model("sp-credential-key").expect("sp-credential-key emitted")["auth"]["key"]["value"],
			"$AZURE_WEST_KEY"
		);
	}

	#[tokio::test]
	async fn imported_azure_models_pass_native_normalization() {
		for name in ["azure-endpoints", "azure-auth"] {
			let input = fs::read_to_string(fixture_path(name)).expect("fixture");
			let result = import_config("litellm", &input).expect("import");
			crate::types::local::NormalizedLocalConfig::from_expanded(
				&crate::config::parse_config("{}".to_string(), None).expect("config"),
				&crate::resource_manager::ResourceFetcher::files_only(),
				crate::types::agent::ListenerTarget {
					gateway_name: "name".into(),
					gateway_namespace: "ns".into(),
					listener_name: None,
					port: None,
				},
				crate::yaml::to_string(&result.config).expect("yaml"),
			)
			.await
			.unwrap_or_else(|error| panic!("generated {name} models must load: {error}"));
		}
	}

	#[test]
	fn emits_only_azure_endpoints_litellm_reaches_the_same_way() {
		let input = fs::read_to_string(fixture_path("azure-endpoints")).expect("fixture");
		let result = import_config("litellm", &input).expect("import");
		let emitted = |name: &str| {
			imported_models(&result)
				.iter()
				.any(|model| model["name"] == name)
		};
		for name in [
			"shared-foundry-agent",
			"agent-first",
			"user-info",
			"fragment",
			"none-version",
			"cloudflare",
			"azure_ai/*",
			"shared-missing",
			"mixed-azure",
			"shadowed-api-base",
		] {
			assert!(!emitted(name), "{name} must not be emitted");
		}
		for name in [
			"shared-foundry",
			"chat-second",
			"custom-host-v1",
			"mixed-foundry",
		] {
			assert!(emitted(name), "{name} must be emitted");
		}
		let providers = result.config["llm"]["providers"]
			.as_array()
			.expect("generated providers");
		assert!(
			providers
				.iter()
				.all(|provider| provider["params"].get("azureResourceName").is_some()),
			"a provider was left behind by a model that was not emitted"
		);
		for source_path in [
			"model_list[23].litellm_params.base_url",
			"credential_list[4].credential_values.base_url",
		] {
			assert_eq!(find_status(&result, source_path), ImportStatus::Exact);
		}
	}

	#[test]
	fn reports_azure_api_version_environment_references_as_manual() {
		let input = fs::read_to_string(fixture_path("environment-references")).expect("fixture");
		let result = import_config("litellm", &input).expect("import");
		assert_eq!(
			find_status(&result, "model_list[0].litellm_params.api_version"),
			ImportStatus::Manual
		);
	}

	#[test]
	fn does_not_emit_litellm_health_for_partial_or_invalid_pairs() {
		let mut partial = ImportPlan::default();
		apply_litellm_health(
			json!({ "allowed_fails": 3 })
				.as_object()
				.expect("router settings object"),
			&mut partial,
		);
		assert!(partial.model_health.is_none());
		assert_eq!(partial.findings.len(), 1);
		assert_eq!(partial.findings[0].status, ImportStatus::Manual);

		let mut invalid = ImportPlan::default();
		apply_litellm_health(
			json!({ "allowed_fails": i32::MAX, "cooldown_time": 60 })
				.as_object()
				.expect("router settings object"),
			&mut invalid,
		);
		assert!(invalid.model_health.is_none());
		assert_eq!(
			invalid
				.findings
				.iter()
				.map(|finding| finding.status)
				.collect::<Vec<_>>(),
			vec![ImportStatus::Manual, ImportStatus::Manual]
		);
	}

	#[test]
	fn maps_zero_litellm_allowed_fails_to_single_failure_threshold() {
		let mut plan = ImportPlan::default();
		apply_litellm_health(
			json!({ "allowed_fails": 0, "cooldown_time": 60 })
				.as_object()
				.expect("router settings object"),
			&mut plan,
		);
		assert_eq!(
			plan.model_health,
			Some(json!({
				"eviction": {
					"consecutiveFailures": 1,
					"duration": "60s",
				}
			}))
		);
		assert_eq!(
			plan
				.findings
				.iter()
				.map(|finding| finding.status)
				.collect::<Vec<_>>(),
			vec![ImportStatus::Approximate, ImportStatus::Approximate]
		);

		let mut negative = ImportPlan::default();
		apply_litellm_health(
			json!({ "allowed_fails": -1, "cooldown_time": 60 })
				.as_object()
				.expect("router settings object"),
			&mut negative,
		);
		assert!(negative.model_health.is_none());
	}

	#[test]
	fn does_not_emit_litellm_health_for_cooldown_only_input() {
		let mut plan = ImportPlan::default();
		apply_litellm_health(
			json!({ "cooldown_time": 60 })
				.as_object()
				.expect("router settings object"),
			&mut plan,
		);
		assert!(plan.model_health.is_none());
		assert_eq!(plan.findings.len(), 1);
		assert_eq!(
			plan.findings[0].source_path,
			"router_settings.cooldown_time"
		);
		assert_eq!(plan.findings[0].status, ImportStatus::Manual);
	}

	#[test]
	fn does_not_emit_litellm_health_for_valid_threshold_with_invalid_duration() {
		for cooldown_time in [json!(0), json!(-5), json!("60s")] {
			let mut plan = ImportPlan::default();
			apply_litellm_health(
				json!({ "allowed_fails": 3, "cooldown_time": cooldown_time })
					.as_object()
					.expect("router settings object"),
				&mut plan,
			);
			assert!(
				plan.model_health.is_none(),
				"cooldown_time {cooldown_time} should not be mapped"
			);
			assert_eq!(
				plan
					.findings
					.iter()
					.map(|finding| (finding.source_path.as_str(), finding.status))
					.collect::<Vec<_>>(),
				vec![
					("router_settings.allowed_fails", ImportStatus::Manual),
					("router_settings.cooldown_time", ImportStatus::Manual),
				]
			);
			assert_eq!(
				plan.findings[0].message,
				"LiteLLM allowed_fails was not mapped because cooldown_time is invalid"
			);
		}
	}

	#[test]
	fn disable_cooldowns_suppresses_litellm_health() {
		let mut plan = ImportPlan::default();
		apply_litellm_health(
			json!({
				"allowed_fails": 3,
				"cooldown_time": 60,
				"disable_cooldowns": true,
			})
			.as_object()
			.expect("router settings object"),
			&mut plan,
		);
		assert!(plan.model_health.is_none());
		assert_eq!(
			plan
				.findings
				.iter()
				.map(|finding| (finding.source_path.as_str(), finding.status))
				.collect::<Vec<_>>(),
			vec![
				("router_settings.disable_cooldowns", ImportStatus::Exact),
				("router_settings.allowed_fails", ImportStatus::Exact),
				("router_settings.cooldown_time", ImportStatus::Exact),
			]
		);
	}

	#[test]
	fn keeps_litellm_health_findings_for_invalid_disable_cooldowns() {
		let mut plan = ImportPlan::default();
		apply_litellm_health(
			json!({
				"allowed_fails": 3,
				"cooldown_time": 60,
				"disable_cooldowns": "yes",
			})
			.as_object()
			.expect("router settings object"),
			&mut plan,
		);
		assert!(plan.model_health.is_none());
		assert_eq!(
			plan
				.findings
				.iter()
				.map(|finding| (finding.source_path.as_str(), finding.status))
				.collect::<Vec<_>>(),
			vec![
				("router_settings.disable_cooldowns", ImportStatus::Manual),
				("router_settings.allowed_fails", ImportStatus::Manual),
				("router_settings.cooldown_time", ImportStatus::Manual),
			]
		);
	}

	fn find_status(result: &ImportResult, source_path: &str) -> ImportStatus {
		result
			.findings
			.iter()
			.find(|finding| finding.source_path == source_path)
			.unwrap_or_else(|| panic!("missing finding for {source_path}"))
			.status
	}

	fn imported_models(result: &ImportResult) -> &Vec<Value> {
		result.config["llm"]["models"]
			.as_array()
			.expect("generated models")
	}

	#[test]
	fn disable_cooldowns_with_fallbacks_requires_manual_migration() {
		let result = import_config(
			"litellm",
			r#"
model_list:
- model_name: primary
  litellm_params:
    model: openai/gpt-4o
- model_name: backup
  litellm_params:
    model: openai/gpt-4o-mini
router_settings:
  fallbacks:
  - primary: [backup]
  allowed_fails: 3
  cooldown_time: 60
  disable_cooldowns: true
"#,
		)
		.expect("import litellm config");

		assert!(
			imported_models(&result)
				.iter()
				.all(|model| model.get("health").is_none())
		);
		for source_path in [
			"router_settings.disable_cooldowns",
			"router_settings.allowed_fails",
			"router_settings.cooldown_time",
		] {
			assert_eq!(find_status(&result, source_path), ImportStatus::Manual);
		}
	}

	#[test]
	fn leaves_litellm_cooldown_overrides_for_manual_migration() {
		let result = import_config(
			"litellm",
			r#"
model_list:
- model_name: primary
  litellm_params:
    model: openai/gpt-4o
    cooldown_time: 5
- model_name: backup
  litellm_params:
    model: openai/gpt-4o-mini
router_settings:
  allowed_fails: 3
  cooldown_time: 60
"#,
		)
		.expect("import litellm config");

		let health_by_model = imported_models(&result)
			.iter()
			.map(|model| {
				(
					model["params"]["model"].as_str().expect("upstream model"),
					model.get("health").cloned(),
				)
			})
			.collect::<HashMap<_, _>>();
		assert_eq!(health_by_model["gpt-4o"], None);
		assert_eq!(
			health_by_model["gpt-4o-mini"],
			Some(json!({
				"eviction": {
					"consecutiveFailures": 4,
					"duration": "60s",
				}
			}))
		);
		assert_eq!(
			find_status(&result, "model_list[0].litellm_params.cooldown_time"),
			ImportStatus::Manual
		);
		assert_eq!(
			find_status(&result, "router_settings.allowed_fails"),
			ImportStatus::Approximate
		);
	}

	#[test]
	fn exception_specific_thresholds_suppress_generic_litellm_health() {
		let result = import_config(
			"litellm",
			r#"
model_list:
- model_name: primary
  litellm_params:
    model: openai/gpt-4o
router_settings:
  allowed_fails: 3
  cooldown_time: 60
  allowed_fails_policy:
    RateLimitErrorAllowedFails: 10
"#,
		)
		.expect("import litellm config");

		assert!(
			imported_models(&result)
				.iter()
				.all(|model| model.get("health").is_none())
		);
		for source_path in [
			"router_settings.allowed_fails_policy",
			"router_settings.allowed_fails",
			"router_settings.cooldown_time",
		] {
			assert_eq!(find_status(&result, source_path), ImportStatus::Manual);
		}
	}

	#[test]
	fn model_info_health_overrides_suppress_health_only_for_that_deployment() {
		for (key, value) in [
			("cooldown_time", "5"),
			("allowed_fails", "0"),
			("allowed_fails_policy", "{ RateLimitErrorAllowedFails: 1 }"),
		] {
			let result = import_config(
				"litellm",
				&format!(
					r#"
model_list:
- model_name: primary
  litellm_params:
    model: openai/gpt-4o
  model_info:
    {key}: {value}
- model_name: backup
  litellm_params:
    model: openai/gpt-4o-mini
router_settings:
  allowed_fails: 3
  cooldown_time: 60
"#
				),
			)
			.expect("import litellm config");

			let health_by_model = imported_models(&result)
				.iter()
				.map(|model| {
					(
						model["params"]["model"].as_str().expect("upstream model"),
						model.get("health").cloned(),
					)
				})
				.collect::<HashMap<_, _>>();
			assert_eq!(health_by_model["gpt-4o"], None);
			assert_eq!(
				health_by_model["gpt-4o-mini"],
				Some(json!({
					"eviction": {
						"consecutiveFailures": 4,
						"duration": "60s",
					}
				}))
			);
			assert_eq!(
				find_status(&result, &format!("model_list[0].model_info.{key}")),
				ImportStatus::Manual
			);
		}
	}

	#[test]
	fn imports_litellm_deployment_ids_and_reports_access_groups() {
		assert_litellm_golden("model-info");
	}

	#[test]
	fn skips_litellm_deployments_inactive_for_the_configured_environment() {
		assert_litellm_golden("model-info-environments");
	}

	#[test]
	fn imports_litellm_supported_environments_without_a_fixed_environment() {
		assert_litellm_golden("model-info-environments-unpinned");
	}

	#[test]
	fn keeps_litellm_deployment_ids_shared_only_with_inactive_deployments() {
		assert_litellm_golden("model-info-environments-shared-id");
	}

	#[test]
	fn supported_environments_follow_only_a_fixed_litellm_environment() {
		for (environment_variables, status, models) in [
			("", ImportStatus::Manual, 2),
			(
				"environment_variables: { LITELLM_ENVIRONMENT: prod }",
				ImportStatus::Exact,
				1,
			),
			(
				"environment_variables: { LITELLM_ENVIRONMENT: true }",
				ImportStatus::Exact,
				1,
			),
		] {
			let result = import_config(
				"litellm",
				&format!(
					r#"
model_list:
- model_name: gated
  litellm_params:
    model: openai/gpt-4o
  model_info:
    supported_environments: [production]
- model_name: open
  litellm_params:
    model: openai/gpt-4o-mini
{environment_variables}
"#
				),
			)
			.expect("import litellm config");

			assert_eq!(
				find_status(&result, "model_list[0].model_info.supported_environments"),
				status
			);
			assert_eq!(imported_models(&result).len(), models);
		}
	}

	#[test]
	fn applies_default_fallbacks_to_routes_without_explicit_fallbacks() {
		assert_litellm_golden("default-fallbacks");
	}

	#[test]
	fn reports_shadowed_and_noop_default_fallbacks() {
		assert_litellm_golden("default-fallbacks-shadowed");
	}

	#[test]
	fn reports_wildcard_default_fallback_limitations() {
		assert_litellm_golden("default-fallbacks-wildcard");
	}

	#[test]
	fn flattens_branching_fallbacks_with_depth_budget() {
		assert_litellm_golden("default-fallbacks-branching");
	}

	#[test]
	fn disables_fallbacks_when_max_fallbacks_is_zero() {
		assert_litellm_golden("default-fallbacks-max-zero");
	}

	#[test]
	fn reports_invalid_max_fallbacks() {
		assert_litellm_golden("default-fallbacks-max-invalid");
	}

	#[test]
	fn disables_explicit_fallbacks_when_max_fallbacks_is_zero_without_defaults() {
		assert_litellm_golden("max-fallbacks-zero-without-defaults");
	}

	#[test]
	fn reports_conditional_fallback_settings_as_manual() {
		assert_litellm_golden("conditional-fallbacks");
	}

	#[test]
	fn counts_unimported_fallback_targets_against_depth() {
		assert_litellm_golden("default-fallbacks-unimported-depth");
	}

	#[test]
	fn imports_unauthenticated_openai_compatible_endpoints() {
		assert_litellm_golden("openai-unauthenticated");
	}

	#[test]
	fn does_not_assume_environment_key_when_litellm_sets_a_global_openai_key() {
		assert_litellm_golden("openai-global-key");
	}

	#[test]
	fn resolves_missing_openai_api_key_from_environment() {
		for api_key in ["", "    api_key: \"\"\n", "    api_key: null\n"] {
			let result = import_config(
				"litellm",
				&format!(
					r#"
model_list:
- model_name: local
  litellm_params:
    model: openai/local
    api_base: http://127.0.0.1:8000/v1
{api_key}"#
				),
			)
			.expect("import litellm config");

			assert_eq!(
				imported_models(&result)[0]["params"]["apiKey"],
				json!("$OPENAI_API_KEY"),
				"api_key {api_key:?}"
			);
			assert_eq!(
				find_status(&result, "model_list[0].litellm_params.api_key"),
				ImportStatus::Approximate
			);
		}
	}

	#[test]
	fn ignored_openai_api_version_does_not_override_credential() {
		let result = import_config(
			"litellm",
			r#"
credential_list:
- credential_name: shared
  credential_values:
    api_key: os.environ/OPENAI_API_KEY
    api_base: http://127.0.0.1:8000/v1
model_list:
- model_name: local
  litellm_params:
    model: openai/local
    litellm_credential_name: shared
    api_version: "2024-02-01"
"#,
		)
		.expect("import litellm config");

		assert_eq!(
			imported_models(&result)[0]["provider"]["reference"],
			json!("imported/litellm/shared")
		);
		assert_eq!(
			find_status(
				&result,
				"model_list[0].litellm_params.litellm_credential_name"
			),
			ImportStatus::Exact
		);
		assert_eq!(
			find_status(&result, "model_list[0].litellm_params.api_version"),
			ImportStatus::Exact
		);
	}

	#[test]
	fn reports_litellm_request_defaults() {
		assert_litellm_golden("request-defaults");
	}

	#[test]
	fn applies_litellm_router_default_params_ahead_of_deployment_values() {
		assert_litellm_golden("router-default-params");
	}

	#[test]
	fn treats_empty_litellm_router_default_params_as_no_op() {
		assert_litellm_golden("router-default-params-empty");

		for (value, status) in [
			("null", ImportStatus::Exact),
			("abc", ImportStatus::Manual),
			("[]", ImportStatus::Manual),
		] {
			let result = import_config(
				"litellm",
				&format!(
					r#"
model_list:
- model_name: chat
  litellm_params:
    model: openai/gpt-4o
    temperature: 0.2
router_settings:
  default_litellm_params: {value}
"#
				),
			)
			.expect("import litellm config");

			assert_eq!(
				imported_models(&result)[0]["defaults"],
				json!({"temperature": 0.2})
			);
			assert_eq!(
				find_status(&result, "router_settings.default_litellm_params"),
				status,
				"{value}"
			);
		}
	}

	#[test]
	fn withholds_request_defaults_agentgateway_would_reject() {
		let result = import_config(
			"litellm",
			r#"
model_list:
- model_name: chat
  litellm_params:
    model: openai/gpt-4o
    temperature: 0.2
    max_tokens: "50"
    stop: [END]
router_settings:
  default_litellm_params:
    temperature: 0.4
"#,
		)
		.expect("import litellm config");

		assert_eq!(
			imported_models(&result)[0]["defaults"],
			json!({"temperature": 0.4, "stop": ["END"]})
		);
		for (source_path, status) in [
			(
				"model_list[0].litellm_params.temperature",
				ImportStatus::Manual,
			),
			(
				"model_list[0].litellm_params.max_tokens",
				ImportStatus::Manual,
			),
			(
				"model_list[0].litellm_params.stop",
				ImportStatus::Approximate,
			),
			(
				"router_settings.default_litellm_params.temperature",
				ImportStatus::Exact,
			),
		] {
			assert_eq!(find_status(&result, source_path), status, "{source_path}");
		}
	}

	#[test]
	fn lists_registered_sources_in_stable_order() {
		assert_eq!(available_sources(), vec!["litellm"]);
	}
}
